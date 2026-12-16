#!/usr/bin/env bash
# ============================================================================
# kronos-ec2-setup.sh â€” PART 1: INSTALL + DATA FETCH
# ============================================================================
# This script prepares an EC2 box and fetches ALL the training data.
# Training is a SEPARATE script: ec2/kronos-train.sh (run it after this one
# finishes, on the GPU box).
#
# RUN THIS ON THE EC2 BOX (Ubuntu 22.04):
#   git clone https://github.com/AdityaToke/Kronos.git && cd Kronos
#   bash ec2/kronos-ec2-setup.sh
#   (then edit ~/kronos/.env and: pm2 restart kronos-fetch)
#
# WHAT IT DOES:
#   1. Installs system deps (python3-venv, node + pm2)
#   2. Clones the Kronos repo and checks out the configured branch
#   3. Creates a venv and installs Python deps (CUDA torch if GPU present)
#   4. Writes .env (you paste the Dhan token in)
#   5. Writes fetch_data.py (Dhan intraday+historical 1-min -> per-day CSVs
#      named DD-MM-YYYY.csv, with rate-limit backoff, retries, disk guard,
#      atomic writes, and a consecutive-failure circuit breaker)
#   6. Starts the fetch as a pm2 background job (kronos-fetch)
#
# WHEN DONE: data_csv/ holds one CSV per trading day. The fetch writes a
# .fetch_done marker when finished. THEN run:  bash ec2/kronos-train.sh
#
# NOTE: this part runs fine on ANY instance type (CPU is enough - it is just
# API calls + CSV writes). The GPU box is only needed for PART 2 (training).
# ============================================================================
set -euo pipefail

# ----------------------------- CONFIG --------------------------------------
# All values can be overridden via environment variables, e.g.:
#   REPO_BRANCH=my-branch bash ec2/kronos-ec2-setup.sh
REPO_URL="${REPO_URL:-https://github.com/AdityaToke/Kronos.git}"    # repo to clone
REPO_BRANCH="${REPO_BRANCH:-feature/AT-BRAT-Captial}"              # branch to check out
WORK_DIR="${WORK_DIR:-$HOME/kronos}"                               # install location
SECURITY_ID="${SECURITY_ID:-25}"                                   # 25 = BankNifty index (IDX_I)
EXCHANGE_SEGMENT="${EXCHANGE_SEGMENT:-0}"                          # 0 = IDX
INSTRUMENT="${INSTRUMENT:-INDEX}"                                  # Dhan instrument type
DAYS_BACK="${DAYS_BACK:-365}"                                      # 1 year (API serves ~90d of 1-min)
# ---------------------------------------------------------------------------

echo "==> [1/6] system packages"
sudo apt-get update -y
sudo apt-get install -y python3.10-venv python3-pip git curl
if ! command -v node >/dev/null 2>&1; then
  curl -fsSL https://deb.nodesource.com/setup_18.x | sudo -E bash -
  sudo apt-get install -y nodejs
fi
sudo npm install -g pm2

echo "==> [2/6] clone repo ($REPO_URL @ $REPO_BRANCH)"
mkdir -p "$WORK_DIR" && cd "$WORK_DIR"
if [ -d repo ]; then
  (cd repo && git fetch --all && git checkout "$REPO_BRANCH" && git pull --ff-only) ||
    (cd repo && git checkout "$REPO_BRANCH")
else
  git clone "$REPO_URL" repo
  (cd repo && git checkout "$REPO_BRANCH")
fi

echo "==> [3/6] python venv + deps"
python3 -m venv "$WORK_DIR/venv"
source "$WORK_DIR/venv/bin/activate"
pip install --upgrade pip
if nvidia-smi >/dev/null 2>&1; then
  echo "    GPU detected -> installing CUDA torch"
  pip install torch --index-url https://download.pytorch.org/whl/cu121
else
  echo "    No GPU -> installing CPU torch (training will be slow)"
  pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
pip install -r "$WORK_DIR/repo/requirements.txt" requests python-dotenv pyarrow

echo "==> [4/6] .env  (EDIT THIS FILE and paste your real token)"
cat > "$WORK_DIR/.env" <<EOF
# Dhan API access token (paste yours here)
DHAN_ACCESS_TOKEN=PASTE_YOUR_TOKEN_HERE
# Instrument config
SECURITY_ID=$SECURITY_ID
EXCHANGE_SEGMENT=$EXCHANGE_SEGMENT
INSTRUMENT=$INSTRUMENT
# Fetch window (calendar days back)
DAYS_BACK=$DAYS_BACK
# Repo branch used (informational)
REPO_BRANCH=$REPO_BRANCH
EOF
chmod 600 "$WORK_DIR/.env"

echo "==> [5/6] writing fetch script"
cat > "$WORK_DIR/fetch_data.py" <<'PYEOF'
#!/usr/bin/env python3
"""Fetches BankNifty candles from the Dhan API, one CSV per trading day,
into ./data_csv/ named DD-MM-YYYY.csv.

DATA SOURCES (tried in order per day, BOTH at 1-min interval):
  1. POST /charts/intraday   - 1-min candles (API serves ~90 trading days back)
  2. POST /charts/historical - 1-min candles (older history)

CSV FORMAT (what the finetune corpus needs):
  timestamp,open,high,low,close,volume,amount

LOGGING: one line per file, e.g. "Data Created for 16-12-2026 (375 candles,
source=intraday)". Full run summary at the end. Idempotent: existing files
are skipped, so re-runs after a token refresh are safe.

UNATTENDED-SAFE DESIGN (this runs for hours with nobody watching):
  - RATE LIMIT: Dhan data APIs allow 5 req/sec, 100k/day. We send ~1 req/1.2s
    (well under) and treat HTTP 429 / RL001 as a signal to BACK OFF
    exponentially (2s -> 4s -> 8s ... capped 60s), then retry the same day.
  - RETRIES: transient network/5xx errors retried up to 3 times per endpoint.
  - FAILURE CAP: if >30 consecutive days fail (token dead, API down, IP
    blocked), the run ABORTS instead of burning the whole quota failing.
  - DISK GUARD: checks free disk space every 50 files; aborts if <1 GB left
    (a full disk mid-write would corrupt the corpus silently).
  - PARTIAL-WRITE SAFETY: each CSV is written to a .tmp file then renamed, so
    a crash mid-write never leaves a truncated file that the corpus builder
    would silently ingest.
  - PROGRESS HEARTBEAT: every 25 files, a progress line with elapsed time so
    `pm2 logs` shows liveness even during long silent stretches."""
import os, sys, time, datetime as dt
import requests, pandas as pd
from dotenv import load_dotenv

HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(HERE, '.env'))

TOKEN = os.environ['DHAN_ACCESS_TOKEN']
SECID = os.environ.get('SECURITY_ID', '25')
SEG   = os.environ.get('EXCHANGE_SEGMENT', '0')
INSTR = os.environ.get('INSTRUMENT', 'INDEX')
DAYS  = int(os.environ.get('DAYS_BACK', '365'))
OUT   = os.path.join(HERE, 'data_csv')
os.makedirs(OUT, exist_ok=True)

BASE = 'https://api.dhan.co/v2/charts'
HEAD = {'access-token': TOKEN, 'Content-Type': 'application/json',
        'Accept': 'application/json'}

MAX_RETRIES = 3          # per endpoint per day
BACKOFF_BASE = 2.0       # seconds; doubles per retry, capped
BACKOFF_CAP = 60.0
CONSECUTIVE_FAIL_LIMIT = 30   # abort after this many consecutive dead days
MIN_FREE_GB = 1.0             # abort when free disk drops below this
START_TS = time.time()


def log(msg):
    """Timestamped log line - pm2 prefixes are enough, keep lines greppable."""
    print(msg, flush=True)


def free_disk_gb():
    """Free disk space in GB (POSIX statvfs via os, with a Windows fallback)."""
    try:
        import shutil
        return shutil.disk_usage(HERE).free / (1024 ** 3)
    except Exception:
        return 999.0  # cannot measure -> do not block


def trading_days(days_back):
    d = dt.date.today() - dt.timedelta(days=days_back)
    while d <= dt.date.today():
        if d.weekday() < 5:  # Mon-Fri; holidays return empty and are skipped
            yield d
        d += dt.timedelta(days=1)


def call_chart(endpoint, day, interval):
    """One API call. Returns ('ok', df) | ('empty', None) | ('retry', None) |
    ('fatal', None). Retries transient failures with exponential backoff."""
    body = {'securityId': SECID, 'exchangeSegment': SEG, 'instrument': INSTR,
            'interval': interval, 'fromDate': day.isoformat(),
            'toDate': day.isoformat()}
    delay = BACKOFF_BASE
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.post(f'{BASE}/{endpoint}', headers=HEAD, json=body,
                              timeout=30)
        except requests.exceptions.RequestException as e:
            log(f'{day.isoformat()} {endpoint} network error (attempt '
                f'{attempt}/{MAX_RETRIES}): {e}')
            if attempt == MAX_RETRIES:
                return 'retry', None
            time.sleep(delay); delay = min(delay * 2, BACKOFF_CAP)
            continue
        if r.status_code == 401:
            log('TOKEN EXPIRED (HTTP 401) - refresh DHAN_ACCESS_TOKEN in .env '
                'then: pm2 restart kronos-fetch')
            return 'fatal', None
        if r.status_code == 429 or 'RATE_LIMIT' in r.text[:200]:
            log(f'{day.isoformat()} rate-limited (attempt {attempt}/'
                f'{MAX_RETRIES}) - backing off {delay:.0f}s')
            time.sleep(delay); delay = min(delay * 2, BACKOFF_CAP)
            continue
        if r.status_code >= 500:
            log(f'{day.isoformat()} {endpoint} HTTP {r.status_code} '
                f'(attempt {attempt}/{MAX_RETRIES})')
            if attempt == MAX_RETRIES:
                return 'retry', None
            time.sleep(delay); delay = min(delay * 2, BACKOFF_CAP)
            continue
        if r.status_code != 200:
            log(f'{day.isoformat()} {endpoint} HTTP {r.status_code} (no retry)')
            return 'empty', None
        j = r.json()
        opens = j.get('open') or []
        if not opens:
            return 'empty', None  # holiday / beyond API range
        n = len(opens)
        return 'ok', pd.DataFrame({
            'timestamp':  j['timestamps'],
            'open':       j['open'],
            'high':       j['high'],
            'low':        j['low'],
            'close':      j['close'],
            'volume':     j.get('volume', [0] * n),
        })
    return 'retry', None


def fetch_day(day):
    """Returns (dataframe, source) or (None, reason). Tries intraday 1-min
    first; falls back to historical 1-min for older days."""
    for endpoint, source in (('intraday', 'intraday'),
                             ('historical', 'historical-1min')):
        status, df = call_chart(endpoint, day, 1)
        if status == 'fatal':
            sys.exit(2)
        if status == 'ok':
            return df, source
        if status == 'retry':
            # transient failure on this endpoint - try the next one, but the
            # day is counted as failed if both fail
            continue
        # 'empty' on this endpoint -> try the next
    return None, 'no-data'


def main():
    got = skip = empty = 0
    consecutive_fails = 0
    since_check = 0
    for day in trading_days(DAYS):
        name = day.strftime('%d-%m-%Y') + '.csv'   # DD-MM-YYYY.csv
        out = os.path.join(OUT, name)
        if os.path.exists(out):
            skip += 1
            continue

        # DISK GUARD every 50 fetched files.
        if since_check >= 50:
            free = free_disk_gb()
            if free < MIN_FREE_GB:
                log(f'ABORT: free disk {free:.2f} GB < {MIN_FREE_GB} GB - '
                    f'fetch stopped before corrupting the corpus')
                sys.exit(3)
            since_check = 0

        df, source = fetch_day(day)
        if df is None:
            log(f'{day.isoformat()} no data (holiday or beyond API range)')
            empty += 1
            consecutive_fails += 1
            if consecutive_fails >= CONSECUTIVE_FAIL_LIMIT:
                log(f'ABORT: {consecutive_fails} consecutive dead days - '
                    f'token/API/IP problem. Fix and re-run (idempotent).')
                sys.exit(4)
            continue
        consecutive_fails = 0

        df['amount'] = df['volume'] * df['close']
        # PARTIAL-WRITE SAFETY: write to .tmp then atomic rename.
        tmp = out + '.tmp'
        df.to_csv(tmp, index=False)
        os.replace(tmp, out)
        got += 1
        since_check += 1
        log(f'Data Created for {day.strftime("%d-%m-%Y")} '
            f'({len(df)} candles, source={source})')

        if got % 25 == 0:
            mins = (time.time() - START_TS) / 60
            log(f'--- progress: {got} files fetched, {skip} skipped, '
                f'{empty} empty, elapsed {mins:.1f} min ---')

        time.sleep(1.2)  # ~0.83 req/s, well under the 5 req/s data-API limit

    mins = (time.time() - START_TS) / 60
    log(f'FETCH DONE fetched={got} skipped={skip} empty={empty} '
        f'elapsed={mins:.1f}min')
    open(os.path.join(HERE, '.fetch_done'), 'w').write('done')


if __name__ == '__main__':
    main()
PYEOF

# ---- pm2: start the fetch job ---------------------------------------------
cat > "$WORK_DIR/ecosystem-fetch.config.js" <<'JSEOF'
module.exports = {
  apps: [
    { name: 'kronos-fetch',
      script: 'venv/bin/python',
      args: 'fetch_data.py',
      cwd: __dirname,
      autorestart: false,          // one-shot; exits when the year is fetched
      max_restarts: 3,
      out_file: 'logs/fetch.log', error_file: 'logs/fetch.err' },
  ],
};
JSEOF

echo "==> [6/6] starting pm2 fetch job"
mkdir -p "$WORK_DIR/logs"
cd "$WORK_DIR"
pm2 start ecosystem-fetch.config.js
pm2 save

cat <<EOF

==============================================================
 PART 1 COMPLETE - DATA FETCH RUNNING
   1. EDIT $WORK_DIR/.env  -> paste your DHAN_ACCESS_TOKEN
   2. pm2 restart kronos-fetch
   3. watch:  pm2 logs kronos-fetch
   4. when fetch logs "FETCH DONE", the data is ready.
   5. THEN run PART 2 (training):  bash ec2/kronos-train.sh
      (on the GPU box - see the header of that script)
==============================================================
EOF
