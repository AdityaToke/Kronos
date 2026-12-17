#!/usr/bin/env bash
# ============================================================================
# kronos-ec2-setup.sh - PART 1: INSTALL + DATA FETCH
# ============================================================================
# Prepares an EC2 box (any Ubuntu version) and fetches ALL training data.
# Training is a SEPARATE script: ec2/kronos-train.sh (run it after this one
# finishes, on the GPU box).
#
# RUN THIS ON THE EC2 BOX:
#   1. Copy-paste this script onto the box (e.g. ~/kronos-ec2-setup.sh)
#   2. bash ~/kronos-ec2-setup.sh
#   3. Edit ~/kronos/.env  -> paste your DHAN_ACCESS_TOKEN
#   4. pm2 restart kronos-fetch
#
# (The script clones the Kronos CODE itself into ~/kronos/repo - you do NOT
#  need to clone anything manually.)
#
# WHAT IT DOES:
#   1. Installs system deps (version-agnostic: python3-venv, python3-pip)
#   2. Clones the Kronos repo and checks out the configured branch
#   3. Creates a venv and installs Python deps - FAULT-TOLERANT: if the
#      repo's pinned requirements fail to build (old pins vs new Python),
#      it falls back to unpinned binary wheels automatically
#   4. Writes .env (you paste the Dhan token in)
#   5. Writes fetch_data.py (Dhan intraday+historical 1-min -> per-day CSVs
#      named DD-MM-YYYY.csv, with rate-limit backoff, retries, disk guard,
#      atomic writes, and a consecutive-failure circuit breaker)
#   6. Starts the fetch as a pm2 background job (kronos-fetch)
#
# IDEMPOTENT: safe to re-run after any failure - completed steps are skipped
# or repeated harmlessly.
#
# WHEN DONE: data_csv/ holds one CSV per trading day and a .fetch_done marker
# appears. THEN run PART 2:  bash ec2/kronos-train.sh   (on the GPU box)
#
# NOTE: this part runs fine on ANY instance type (CPU is enough - it is just
# API calls + CSV writes). The GPU box is only needed for PART 2 (training).
# ============================================================================
#
# INSTANCE GUIDANCE:
#   - Fetch (PHASE A) runs fine on ANY instance (CPU is enough).
#   - Training (PHASE B) needs a GPU: g4dn.xlarge spot (T4 16GB) recommended.
#     On a CPU-only box training will be VERY slow.
# ============================================================================
set -uo pipefail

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
# Version-agnostic package names: python3-venv/python3-pip resolve to whatever
# Python version this OS ships (3.10 on 22.04, 3.12 on 24.04, ...).
sudo apt-get install -y python3-venv python3-pip git curl
if ! command -v node >/dev/null 2>&1; then
  curl -fsSL https://deb.nodesource.com/setup_18.x | sudo -E bash -
  sudo apt-get install -y nodejs
fi
sudo npm install -g pm2

echo "==> [2/6] clone the Kronos code ($REPO_URL @ $REPO_BRANCH)"
# NOTE: this script itself is copy-pasted onto the box - its location is
# irrelevant. The clone below fetches the KRONOS CODE (model/ + finetune_csv/)
# that training needs. It always lands at ~/kronos/repo.
mkdir -p "$WORK_DIR" && cd "$WORK_DIR"
if [ -d repo/.git ]; then
  echo "    ~/kronos/repo already exists - updating it"
  (cd repo && git fetch --all && git checkout "$REPO_BRANCH" && git pull --ff-only) ||
    (cd repo && git checkout "$REPO_BRANCH")
else
  echo "    cloning fresh"
  rm -rf repo                       # half-clone from a failed earlier run
  git clone "$REPO_URL" repo
  (cd repo && git checkout "$REPO_BRANCH")
fi

echo "==> [3/6] python venv + deps"
# Recreate the venv only if missing (re-runs keep the existing one).
if [ ! -d venv ]; then
  python3 -m venv venv
fi
# shellcheck disable=SC1091
source venv/bin/activate
pip install --upgrade pip

echo "    [3a] torch (CUDA if GPU present, else CPU)"
# GPU DETECTION - do NOT rely on nvidia-smi alone. On many EC2 deep-learning
# AMIs the kernel driver is loaded but the nvidia-smi userspace binary is
# missing (nvidia-utils pkg not installed), which made this check silently
# fall back to CPU torch on a T4 box. Detect via PCI bus + kernel driver too.
GPU_PRESENT=0
if nvidia-smi >/dev/null 2>&1; then
  GPU_PRESENT=1
elif lspci 2>/dev/null | grep -qi 'nvidia.*\(3d controller\|vga\|processing accelerators\)'; then
  GPU_PRESENT=1
elif [ -f /proc/driver/nvidia/version ]; then
  GPU_PRESENT=1
fi

if [ "$GPU_PRESENT" -eq 1 ]; then
  echo "    GPU detected -> installing CUDA torch"
  # CUDA WHEEL SELECTION - the old cu121 index has NO wheels for newer Pythons
  # (e.g. Python 3.14): pip fails with 'No matching distribution found' and the
  # script used to continue with whatever torch was already there (often CPU).
  # Try newest CUDA indexes first; each supports different Python versions.
  # cu128 was verified working with Python 3.14 + Tesla T4 (torch 2.11.0+cu128).
  TORCH_OK=0
  for CU_INDEX in cu128 cu126 cu121; do
    echo "    trying torch from ${CU_INDEX} index..."
    if pip install torch --index-url "https://download.pytorch.org/whl/${CU_INDEX}" 2>/dev/null; then
      TORCH_OK=1
      break
    fi
  done
  if [ "$TORCH_OK" -eq 0 ]; then
    echo "    WARN: no CUDA wheel matched this Python - falling back to CPU torch"
    pip install torch --index-url https://download.pytorch.org/whl/cpu
  fi
else
  echo "    No GPU -> installing CPU torch (training will be slow)"
  pip install torch --index-url https://download.pytorch.org/whl/cpu
fi

echo "    [3b] repo requirements (fault-tolerant)"
# The repo pins OLD versions (matplotlib==3.9.3 etc.) that have no prebuilt
# wheels for newer Pythons -> pip tries to COMPILE numpy from source and dies.
# Strategy: try the pinned install first; if it fails, fall back to UNPINNED
# binary wheels (latest versions, prebuilt, no compilation). The Kronos code
# is not sensitive to these minor versions.
if ! pip install -r repo/requirements.txt requests python-dotenv pyarrow 2>pip_err.log; then
  echo "    WARN: pinned requirements failed (old pins vs new Python)."
  echo "    Falling back to unpinned binary wheels..."
  pip install numpy pandas matplotlib tqdm einops huggingface_hub safetensors requests python-dotenv pyarrow
fi
rm -f pip_err.log

echo "    [3c] verifying the core stack imports"
if ! python -c "import numpy, pandas, matplotlib, torch, einops, huggingface_hub, safetensors" 2>/dev/null; then
  echo "FATAL: core Python deps failed to install. Paste the pip output above"
  echo "       to get help. The fetch below will NOT work without them."
  exit 1
fi
echo "    deps OK"

# [3d] VERIFY CUDA ACTUALLY WORKS - the failure this guards against: torch
# installs fine but is the +cpu build, and training silently runs at ~1/18
# speed on the T4. If a GPU was detected but torch cannot use it, that is a
# FATAL misconfiguration (better to fail now than burn 90 CPU-hours).
if [ "$GPU_PRESENT" -eq 1 ]; then
  if python -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    python -c "import torch; print(f'    CUDA OK: torch {torch.__version__} -> '
              f'{torch.cuda.get_device_name(0)}')"
  else
    echo "FATAL: GPU hardware detected but torch.cuda.is_available() is False."
    echo "       torch is probably the +cpu build. Fix manually:"
    echo "         source $WORK_DIR/venv/bin/activate"
    echo "         pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128"
    echo "       (try cu126/cu121 if cu128 has no wheel for this Python)"
    exit 1
  fi
else
  python -c "import torch; print(f'    torch {torch.__version__} (CPU build - training will be slow)')"
fi

echo "==> [4/6] .env  (EDIT THIS FILE and paste your real token)"
cat > .env <<EOF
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
chmod 600 .env

echo "==> [5/6] writing worker scripts (fetch + train)"
cat > "$WORK_DIR/fetch_data.py" <<'PYEOF'
#!/usr/bin/env python3
"""Fetches BankNifty 1-min candles from the Dhan API into ./data_csv/,
one CSV per trading day named DD-MM-YYYY.csv.

API STRATEGY (corrected after live testing):
  - ONLY /charts/intraday is used, with interval=1. This endpoint serves
    1-min candles up to 5 YEARS back (in windows of max 90 days per call).
  - /charts/historical is NOT used: it returns DAILY candles only and does
    not accept an interval parameter (sending one returns HTTP 400).

FETCH STRATEGY:
  - Walk backwards from today in 80-day windows (safety margin under the
    90-day cap). ~5 API calls cover a full year - far fewer than day-by-day.
  - Each window's candles are split into per-day CSVs by their IST date.
  - Idempotent: existing day files are skipped, so re-runs after a token
    refresh or interruption resume where they left off.

CSV FORMAT (what the finetune corpus needs):
  timestamp,open,high,low,close,volume,amount

LOGGING: one line per file, e.g. "Data Created for 16-12-2026 (375 candles)".
Full run summary at the end.

UNATTENDED-SAFE DESIGN (this runs for a while with nobody watching):
  - RATE LIMIT: Dhan data APIs allow 5 req/sec, 100k/day. We send ~1 req/1.2s
    and treat HTTP 429 / RL001 as a signal to BACK OFF exponentially
    (2s -> 4s -> 8s ... capped 60s), then retry the same window.
  - RETRIES: transient network/5xx errors retried up to 3 times per window.
  - FAILURE CAP: if >5 consecutive windows fail (token dead, API down, IP
    blocked), the run ABORTS instead of burning the whole quota failing.
  - DISK GUARD: checks free disk space every window; aborts if <1 GB left.
  - PARTIAL-WRITE SAFETY: each CSV is written to a .tmp file then renamed, so
    a crash mid-write never leaves a truncated file that the corpus builder
    would silently ingest.
  - PROGRESS HEARTBEAT: every window, a progress line with elapsed time."""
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

MAX_RETRIES = 3          # per window
BACKOFF_BASE = 2.0       # seconds; doubles per retry, capped
BACKOFF_CAP = 60.0
CONSECUTIVE_FAIL_LIMIT = 5    # abort after this many consecutive dead windows
MIN_FREE_GB = 1.0             # abort when free disk drops below this
WINDOW_DAYS = 80              # under the API's 90-day-per-call cap
IST = dt.timedelta(hours=5, minutes=30)
START_TS = time.time()


def log(msg):
    print(msg, flush=True)


def free_disk_gb():
    try:
        import shutil
        return shutil.disk_usage(HERE).free / (1024 ** 3)
    except Exception:
        return 999.0  # cannot measure -> do not block


def call_intraday(start_day, end_day):
    """One API call for a date window. Returns ('ok', df) | ('empty', None) |
    ('retry', None) | ('fatal', None). Retries transient failures with
    exponential backoff."""
    body = {'securityId': SECID, 'exchangeSegment': SEG, 'instrument': INSTR,
            'interval': 1, 'oi': False,
            'fromDate': start_day.isoformat(), 'toDate': end_day.isoformat()}
    delay = BACKOFF_BASE
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.post(f'{BASE}/intraday', headers=HEAD, json=body,
                              timeout=60)
        except requests.exceptions.RequestException as e:
            log(f'window {start_day}..{end_day} network error '
                f'(attempt {attempt}/{MAX_RETRIES}): {e}')
            if attempt == MAX_RETRIES:
                return 'retry', None
            time.sleep(delay); delay = min(delay * 2, BACKOFF_CAP)
            continue
        if r.status_code == 401:
            log('TOKEN EXPIRED (HTTP 401) - refresh DHAN_ACCESS_TOKEN in .env '
                'then: pm2 restart kronos-fetch')
            return 'fatal', None
        if r.status_code == 429 or 'RATE_LIMIT' in r.text[:200]:
            log(f'window {start_day}..{end_day} rate-limited '
                f'(attempt {attempt}/{MAX_RETRIES}) - backing off {delay:.0f}s')
            time.sleep(delay); delay = min(delay * 2, BACKOFF_CAP)
            continue
        if r.status_code >= 500:
            log(f'window {start_day}..{end_day} HTTP {r.status_code} '
                f'(attempt {attempt}/{MAX_RETRIES})')
            if attempt == MAX_RETRIES:
                return 'retry', None
            time.sleep(delay); delay = min(delay * 2, BACKOFF_CAP)
            continue
        if r.status_code != 200:
            log(f'window {start_day}..{end_day} HTTP {r.status_code}: '
                f'{r.text[:200]} (no retry)')
            return 'empty', None
        j = r.json()
        opens = j.get('open') or []
        if not opens:
            return 'empty', None  # no data in this window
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


def build_windows(days_back):
    """Date windows walking backwards from today, each <= WINDOW_DAYS long.
    Returns oldest-first list of (start, end) with end EXCLUSIVE (the API's
    toDate is non-inclusive per docs)."""
    today = dt.date.today()
    oldest = today - dt.timedelta(days=days_back)
    windows = []
    end = today + dt.timedelta(days=1)   # exclusive end = tomorrow
    while end > oldest:
        start = max(end - dt.timedelta(days=WINDOW_DAYS), oldest)
        windows.append((start, end))
        end = start
    windows.reverse()  # oldest first
    return windows


def main():
    windows = build_windows(DAYS)
    log(f'fetch plan: {len(windows)} window(s) of <= {WINDOW_DAYS} days, '
        f'covering {windows[0][0]} .. {windows[-1][1] - dt.timedelta(days=1)}')

    got = skip = 0
    consecutive_fails = 0
    for w_no, (start, end) in enumerate(windows, 1):
        # DISK GUARD before each window.
        free = free_disk_gb()
        if free < MIN_FREE_GB:
            log(f'ABORT: free disk {free:.2f} GB < {MIN_FREE_GB} GB - '
                f'fetch stopped before corrupting the corpus')
            sys.exit(3)

        status, df = call_intraday(start, end)
        if status == 'fatal':
            sys.exit(2)
        if status in ('retry', 'empty'):
            consecutive_fails += 1
            log(f'window {start}..{end}: {status} '
                f'({consecutive_fails}/{CONSECUTIVE_FAIL_LIMIT} consecutive)')
            if consecutive_fails >= CONSECUTIVE_FAIL_LIMIT:
                log(f'ABORT: {consecutive_fails} consecutive dead windows - '
                    f'token/API/IP problem. Fix and re-run (idempotent).')
                sys.exit(4)
            continue
        consecutive_fails = 0

        # Split the window's candles into per-day CSVs by IST date.
        df['amount'] = df['volume'] * df['close']
        ist_dt = pd.to_datetime(df['timestamp'], unit='s') + IST
        df['ist_date'] = ist_dt.dt.date

        window_new = 0
        for day, day_df in df.groupby('ist_date'):
            name = day.strftime('%d-%m-%Y') + '.csv'
            out = os.path.join(OUT, name)
            if os.path.exists(out):
                skip += 1
                continue
            day_df = day_df.drop(columns=['ist_date'])
            tmp = out + '.tmp'
            day_df.to_csv(tmp, index=False)
            os.replace(tmp, out)
            got += 1
            window_new += 1
            log(f'Data Created for {day.strftime("%d-%m-%Y")} '
                f'({len(day_df)} candles)')

        mins = (time.time() - START_TS) / 60
        log(f'--- window {w_no}/{len(windows)} ({start}..{end}): '
            f'{window_new} new files, total {got} fetched / {skip} skipped, '
            f'elapsed {mins:.1f} min ---')

        time.sleep(1.2)  # ~0.83 req/s, well under the 5 req/s data-API limit

    mins = (time.time() - START_TS) / 60
    log(f'FETCH DONE fetched={got} skipped={skip} elapsed={mins:.1f}min')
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
