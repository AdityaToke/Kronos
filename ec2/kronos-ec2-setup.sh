#!/usr/bin/env bash
# ============================================================================
# kronos-ec2-setup.sh — one-shot setup for Kronos finetune on EC2 (Ubuntu 22.04)
#
# USAGE (on a fresh EC2 Ubuntu 22.04 box):
#   1. Edit the CONFIG section below (repo branch, days back, etc).
#   2. bash kronos-ec2-setup.sh
#   3. Edit ~/kronos/.env  -> paste your DHAN_ACCESS_TOKEN
#   4. pm2 restart kronos-fetch
#
# WHAT IT DOES:
#   1. Installs system deps (python3-venv, node + pm2)
#   2. Clones the Kronos repo and checks out the configured branch
#   3. Creates a venv and installs Python deps (CUDA torch if GPU present)
#   4. Writes .env (you paste the Dhan token in)
#   5. Writes fetch_data.py (Dhan historical -> per-day CSVs) and
#      train.py (waits for fetch, builds corpus, finetunes tokenizer+predictor)
#   6. Starts both as pm2 background jobs (fetch first; train waits on marker)
#
# RECOMMENDED INSTANCE: g4dn.xlarge spot (T4 16GB) for training.
# On a CPU-only box everything still runs but training is VERY slow.
# ============================================================================
set -euo pipefail

# ----------------------------- CONFIG --------------------------------------
REPO_URL="${REPO_URL:-https://github.com/AdityaToke/Kronos.git}"
REPO_BRANCH="${REPO_BRANCH:-feature/AT-BRAT-Captial}"                 # <-- change to your branch
WORK_DIR="${WORK_DIR:-$HOME/kronos}"                 # install location
SECURITY_ID="${SECURITY_ID:-25}"                     # 25 = BankNifty index (IDX_I)
EXCHANGE_SEGMENT="${EXCHANGE_SEGMENT:-0}"            # 0 = IDX
INSTRUMENT="${INSTRUMENT:-INDEX}"                    # Dhan instrument type
DAYS_BACK="${DAYS_BACK:-365}"                        # 1 year (API serves ~90d of 1-min)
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

echo "==> [5/6] writing worker scripts"

# ---- fetch_data.py: Dhan historical -> per-day CSVs -----------------------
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

# ---- train.py: shards -> corpus.csv -> finetune tokenizer + predictor ------
# ============================================================================
# train.py - the TRAINING stage. Runs under pm2 as `kronos-train`.
#
# PIPELINE (each stage marker-gated, so the whole thing is resumable):
#   [waits for .fetch_done marker from fetch_data.py]
#         |
#         v
#   1. MERGE  : corpus/shard_*.parquet -> finetune_csv/data/BN_1min_all.csv
#               (the finetune pipeline reads ONE csv via pd.read_csv, so the
#                shards are merged into a single file in the EXACT format it
#                expects - see FORMAT NOTES below)
#         |
#         v
#   2. CONFIG : writes finetune_csv/configs/config_bn_1min.yaml
#               (our BankNifty finetune config - data path, epochs, batch
#                size tuned for a single T4 16GB GPU)
#         |
#         v
#   3. TRAIN  : python finetune_csv/train_sequential.py --config <yaml>
#               (tokenizer finetune first, then predictor - the repo's own
#                sequential pipeline; markers make re-runs skip completed
#                stages)
#
# FORMAT NOTES (why the merge step exists - these MUST match the repo):
#   - Column name is `timestamps` (WITH the s) - our fetch writes `timestamp`,
#     so the merge renames it. A wrong name here = training crashes on the
#     first batch with a KeyError.
#   - Timestamp format "YYYY/MM/DD H:MM" (the repo's sample CSV style) -
#     pd.to_datetime parses it fine and the dataset derives minute/hour/weekday
#     features from it.
#   - The dataset reads columns BY NAME (feature_list), so our o/h/l/c order
#     is fine.
#   - The dataset does its own chronological train/val split (90/10 by
#     default) over the single merged file - so the merge MUST be strictly
#     timestamp-sorted or the split leaks future data into the past.
# ============================================================================
cat > "$WORK_DIR/train.py" <<'PYEOF'
#!/usr/bin/env python3
"""Waits for the fetch marker, merges corpus shards into the single CSV the
finetune pipeline expects, writes our BN config yaml, then runs the repo's
sequential finetune (tokenizer -> predictor). Marker files make every stage
resumable/skippable. Run under pm2 as `kronos-train`."""
import os, sys, glob, time, subprocess, datetime as dt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, 'repo')
FT   = os.path.join(REPO, 'finetune_csv')          # finetune_csv/ in the repo
MARKER_FETCH = os.path.join(HERE, '.fetch_done')
MARKER_MERGE = os.path.join(HERE, '.merge_done')
MARKER_TOK   = os.path.join(HERE, '.tokenizer_done')
MARKER_PRED  = os.path.join(HERE, '.predictor_done')
CORPUS_DIR   = os.path.join(HERE, 'corpus')        # shards from build step
MERGED_CSV   = os.path.join(FT, 'data', 'BN_1min_all.csv')
CONFIG_YAML  = os.path.join(FT, 'configs', 'config_bn_1min.yaml')


def log(msg):
    print(msg, flush=True)


def wait_for_fetch():
    """Polls for the fetch marker every 5 min. fetch_data.py writes it ONLY
    after its final summary line, so training can never start on a partial
    dataset."""
    while not os.path.exists(MARKER_FETCH):
        log('waiting for fetch to finish (marker .fetch_done missing)...')
        time.sleep(300)


def parse_day_file(path):
    """'16-12-2026.csv' -> datetime(2026, 12, 16). Returns None for strays."""
    name = os.path.basename(path)
    try:
        return dt.datetime.strptime(name.replace('.csv', ''), '%d-%m-%Y')
    except ValueError:
        return None


def build_corpus():
    """Builds a SHARDED corpus (one parquet shard per ~30 days) instead of
    one giant CSV.

    WHY SHARDED PARQUET, NOT ONE BIG CSV:
      - A single ~80k-row CSV is one write: a crash mid-write leaves a
        truncated file that silently poisons the whole training set.
      - Parquet is columnar + typed: no float-format drift, ~5-10x smaller
        than CSV, and pandas reads it back without re-parsing 80k strings.
      - Shards are resumable: each shard is written atomically (.tmp ->
        rename) and existing shards are skipped on re-run. A crash at shard
        5 of 7 costs nothing - re-run rebuilds only 5..7.

    SEQUENCING: shards are built in strict date order (files parsed by their
    DD-MM-YYYY name, not lexical order), rows sorted by timestamp inside each
    shard, and shard N+1 always starts after shard N ends - so the global
    stream is continuous and ordered."""
    if os.path.exists(CORPUS_DONE):
        print('corpus already built - skip')
        return
    os.makedirs(CORPUS_DIR, exist_ok=True)

    # Parse real dates from filenames; ignore anything that doesn't match.
    dated = []
    for f in glob.glob(os.path.join(HERE, 'data_csv', '*.csv')):
        d = parse_day_file(f)
        if d is not None:
            dated.append((d, f))
    if not dated:
        sys.exit('no dated CSVs found - fetch failed?')
    dated.sort(key=lambda x: x[0])  # true chronological order

    SHARD_DAYS = 30
    shard_no = 0
    total_rows = 0
    shard_start = None
    shard_end = None
    buf = []
    buf_dates = []

    def flush_shard():
        nonlocal shard_no, total_rows, buf, buf_dates, shard_start, shard_end
        if not buf:
            return
        df = pd.concat(buf).sort_values('timestamp').reset_index(drop=True)
        out = os.path.join(CORPUS_DIR, f'shard_{shard_no:03d}.parquet')
        tmp = out + '.tmp'
        df.to_parquet(tmp, index=False)
        os.replace(tmp, out)
        total_rows += len(df)
        print(f'corpus shard {shard_no:03d}: {len(df)} candles '
              f'({shard_start:%d-%m-%Y} .. {shard_end:%d-%m-%Y})')
        shard_no += 1
        buf, buf_dates = [], []

    for d, f in dated:
        if buf and (buf_dates[-1] - buf_dates[0]).days >= SHARD_DAYS:
            flush_shard()
        buf.append(pd.read_csv(f))
        buf_dates.append(d)
        if shard_start is None:
            shard_start = d
        shard_end = d
    flush_shard()

    # Manifest: lets the finetune config (and us) verify coverage at a glance.
    with open(os.path.join(CORPUS_DIR, 'manifest.txt'), 'w') as mf:
        mf.write(f'shards={shard_no}\n')
        mf.write(f'candles={total_rows}\n')
        mf.write(f'range={dated[0][0]:%d-%m-%Y}..{dated[-1][0]:%d-%m-%Y}\n')
        mf.write('order=chronological, shards are consecutive date blocks\n')
    open(CORPUS_DONE, 'w').write('done')
    print(f'CORPUS DONE: {shard_no} shards, {total_rows} candles, '
          f'{dated[0][0]:%d-%m-%Y} .. {dated[-1][0]:%d-%m-%Y} '
          f'-> {CORPUS_DIR}')


def merge_shards():
    """Merges corpus/shard_*.parquet into ONE csv in the finetune format.

    WHY MERGE AT ALL: finetune_csv's CustomKlineDataset does
    `pd.read_csv(data_path)` - a single file, no directory, no parquet. The
    shards were great for safe incremental building; training needs one file.

    SAFETY: the merged csv is written to .tmp then atomically renamed, so a
    crash mid-merge can never leave a truncated file for training to eat.
    """
    if os.path.exists(MARKER_MERGE):
        log('merge already done - skip')
        return
    shards = sorted(glob.glob(os.path.join(CORPUS_DIR, 'shard_*.parquet')))
    if not shards:
        sys.exit('no corpus shards found - corpus build failed?')
    log(f'merging {len(shards)} shards -> {MERGED_CSV}')
    dfs = [pd.read_parquet(s) for s in shards]
    df = pd.concat(dfs, ignore_index=True)

    # FORMAT ALIGNMENT with finetune_csv (see FORMAT NOTES in the header):
    df = df.rename(columns={'timestamp': 'timestamps'})          # name fix
    df['timestamps'] = pd.to_datetime(df['timestamps'])          # epoch -> dt
    # IST display format matching the repo's sample CSV style
    df['timestamps'] = df['timestamps'].dt.strftime('%Y/%m/%d %H:%M')
    df = df.sort_values('timestamps').reset_index(drop=True)     # strict order
    df = df[['timestamps', 'open', 'high', 'low', 'close', 'volume', 'amount']]

    os.makedirs(os.path.dirname(MERGED_CSV), exist_ok=True)
    tmp = MERGED_CSV + '.tmp'
    df.to_csv(tmp, index=False)
    os.replace(tmp, MERGED_CSV)
    open(MARKER_MERGE, 'w').write('done')
    log(f'MERGE DONE: {len(df)} candles, '
        f'{df["timestamps"].iloc[0]} .. {df["timestamps"].iloc[-1]}')


def write_config():
    """Writes our BankNifty finetune yaml (idempotent - never overwrites an
    edited one, so you can tune epochs by hand and re-run safely)."""
    if os.path.exists(CONFIG_YAML):
        log(f'config exists - skip ({CONFIG_YAML})')
        return
    # Values tuned for ONE T4 (16 GB) on ~80k 1-min candles:
    #   - lookback 512 / predict 48 = the repo's proven windows
    #   - batch_size 8 (32 OOMs on 16GB with 512-lookback sequences)
    #   - epochs lowered from the sample (30/20) - 80k candles overfits fast
    #   - use_cuda true (g4dn.xlarge); auto-falls back to CPU elsewhere
    yaml = f"""# BankNifty 1-min finetune config (auto-generated by kronos-ec2-setup.sh)
# Edit freely - this file is NOT overwritten on re-runs.
data:
  data_path: "{MERGED_CSV}"
  lookback_window: 512
  predict_window: 48
  max_context: 512
  clip: 5.0
  train_ratio: 0.9
  val_ratio: 0.1
  test_ratio: 0.0

training:
  tokenizer_epochs: 10
  basemodel_epochs: 8
  batch_size: 8
  log_interval: 50
  num_workers: 4
  seed: 42
  tokenizer_learning_rate: 0.0002
  predictor_learning_rate: 0.000001
  adam_beta1: 0.9
  adam_beta2: 0.95
  adam_weight_decay: 0.1
  accumulation_steps: 2

model_paths:
  pretrained_tokenizer: "NeoQuasar/Kronos-Tokenizer-base"
  pretrained_predictor: "NeoQuasar/Kronos-small"
  exp_name: "BN_1min_finetune"
  base_path: "{FT}/finetuned/"
  base_save_path: ""
  finetuned_tokenizer: ""
  tokenizer_save_name: "tokenizer"
  basemodel_save_name: "basemodel"

experiment:
  name: "kronos_bn_finetune"
  description: "BankNifty 1-min candles finetune"
  use_comet: false
  train_tokenizer: true
  train_basemodel: true
  skip_existing: false

device:
  use_cuda: true
"""
    with open(CONFIG_YAML, 'w') as f:
        f.write(yaml)
    log(f'config written: {CONFIG_YAML}')


def run_stage():
    """Runs the finetune via the repo's train_sequential.py. That script
    trains tokenizer AND predictor in one invocation (gated by the yaml's
    train_tokenizer/train_basemodel flags), so both our markers are written
    after its single successful run."""
    env = os.environ.copy()
    env['PYTHONPATH'] = REPO
    if os.path.exists(MARKER_TOK) and os.path.exists(MARKER_PRED):
        log('training already done - skip')
        return
    script = os.path.join(FT, 'train_sequential.py')
    if not os.path.exists(script):
        sys.exit(f'FATAL: {script} not found - wrong repo/branch?')
    log('=== running finetune (tokenizer + predictor) ===')
    log(f'    config: {CONFIG_YAML}')
    log('    this takes hours on a T4 - watch the log for epoch lines')
    subprocess.run([sys.executable, script, '--config', CONFIG_YAML],
                   cwd=FT, env=env, check=True)
    open(MARKER_TOK, 'w').write('done')
    open(MARKER_PRED, 'w').write('done')
    log('finetuned weights: repo/finetune_csv/finetuned/BN_1min_finetune/')


wait_for_fetch()
build_corpus()
merge_shards()
write_config()
run_stage()
log('TRAINING PIPELINE COMPLETE')
PYEOF

# ---- pm2 ecosystem ---------------------------------------------------------
cat > "$WORK_DIR/ecosystem.config.js" <<'JSEOF'
module.exports = {
  apps: [
    { name: 'kronos-fetch',
      script: 'venv/bin/python',
      args: 'fetch_data.py',
      cwd: __dirname,
      autorestart: false,          // one-shot; exits when the year is fetched
      max_restarts: 3,
      out_file: 'logs/fetch.log', error_file: 'logs/fetch.err' },
    { name: 'kronos-train',
      script: 'venv/bin/python',
      args: 'train.py',
      cwd: __dirname,
      autorestart: false,
      out_file: 'logs/train.log', error_file: 'logs/train.err' },
  ],
};
JSEOF

echo "==> [6/6] starting pm2 jobs"
mkdir -p "$WORK_DIR/logs"
cd "$WORK_DIR"
pm2 start ecosystem.config.js
pm2 save

cat <<EOF

==============================================================
 SETUP COMPLETE
   1. EDIT $WORK_DIR/.env  -> paste your DHAN_ACCESS_TOKEN
   2. pm2 restart kronos-fetch
   3. watch:  pm2 logs kronos-fetch     (fetch takes a while - 1yr of days)
   4. when fetch logs "FETCH DONE", training starts automatically
   5. watch:  pm2 logs kronos-train
   NOTE: on a CPU-only box training will be VERY slow.
         Recommended: g4dn.xlarge (GPU) for training, then copy the saved
         weights to the cheap inference box and TERMINATE this instance.
   Finetuned weights land under repo/finetune_csv/ (checkpoints dir).
==============================================================
EOF
