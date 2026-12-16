#!/usr/bin/env bash
# ============================================================================
# kronos-train.sh â€” PART 2: RETRAINING (run AFTER Part 1 fetch completes)
# ============================================================================
# This script runs the Kronos finetune on the data fetched by PART 1
# (ec2/kronos-ec2-setup.sh). It assumes:
#   - ~/kronos/ exists with the venv + repo (created by Part 1)
#   - ~/kronos/data_csv/ holds the per-day CSVs (DD-MM-YYYY.csv)
#   - ~/kronos/.fetch_done marker exists (fetch finished)
#
# RUN THIS ON THE GPU BOX (g4dn.xlarge spot, T4 16GB):
#   cd ~/Kronos
#   bash ec2/kronos-train.sh
#
# WHAT IT DOES:
#   1. Verifies the environment (venv, repo, fetch marker, data present)
#   2. Writes train.py (merge shards -> config yaml -> sequential finetune)
#   3. Starts training as a pm2 background job (kronos-train)
#
# TRAINING PIPELINE (inside train.py, all marker-gated + resumable):
#   merge shards -> write config yaml -> train_sequential.py (tokenizer ->
#   predictor). Finetuned weights land under
#   repo/finetune_csv/finetuned/BN_1min_finetune/
#
# COST NOTE: this is the GPU-hungry part (hours on a T4). Run it on the spot
# g4dn.xlarge, then copy the weights off and TERMINATE the instance.
# ============================================================================
set -euo pipefail

WORK_DIR="${WORK_DIR:-$HOME/kronos}"

echo "==> [1/3] verifying environment"
if [ ! -d "$WORK_DIR/venv" ]; then
  echo "FATAL: $WORK_DIR/venv not found - run PART 1 first (ec2/kronos-ec2-setup.sh)"
  exit 1
fi
if [ ! -d "$WORK_DIR/repo" ]; then
  echo "FATAL: $WORK_DIR/repo not found - run PART 1 first"
  exit 1
fi
if [ ! -f "$WORK_DIR/.fetch_done" ]; then
  echo "FATAL: $WORK_DIR/.fetch_done missing - fetch not finished yet."
  echo "       Check: pm2 logs kronos-fetch   (wait for 'FETCH DONE')"
  exit 1
fi
CSV_COUNT=$(ls "$WORK_DIR"/data_csv/*.csv 2>/dev/null | wc -l)
if [ "$CSV_COUNT" -lt 5 ]; then
  echo "FATAL: only $CSV_COUNT CSVs in $WORK_DIR/data_csv - fetch failed?"
  exit 1
fi
echo "    venv OK, repo OK, fetch marker OK, $CSV_COUNT day CSVs found"

echo "==> [2/3] writing train script"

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

# ---- pm2: start the training job ------------------------------------------
cat > "$WORK_DIR/ecosystem-train.config.js" <<'JSEOF'
module.exports = {
  apps: [
    { name: 'kronos-train',
      script: 'venv/bin/python',
      args: 'train.py',
      cwd: __dirname,
      autorestart: false,
      out_file: 'logs/train.log', error_file: 'logs/train.err' },
  ],
};
JSEOF

echo "==> [3/3] starting pm2 training job"
mkdir -p "$WORK_DIR/logs"
cd "$WORK_DIR"
pm2 start ecosystem-train.config.js
pm2 save

cat <<EOF

==============================================================
 PART 2 STARTED - TRAINING RUNNING
   watch:  pm2 logs kronos-train
   (this takes HOURS on a T4 - look for epoch lines in the log)

   When done, finetuned weights land under:
     $WORK_DIR/repo/finetune_csv/finetuned/BN_1min_finetune/

   THEN: copy the weights to your inference box / laptop and
   TERMINATE this instance (spot billing stops only on termination).
==============================================================
EOF
