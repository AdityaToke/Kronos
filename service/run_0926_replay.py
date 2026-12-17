#!/usr/bin/env python3
"""One-off replay of the 09:26 Kronos prediction run for TODAY (17-12-2026).

Fetches BN index 1-min candles from Dhan up to 09:26 IST, POSTs them to the
local kronos-service, and appends the prediction to the contract location:
  BRAT-Capital/server/modules/ccat_v2/data/17_12/kronos-signal.json

Mirrors kronos-client.ts: run "09:26", covers ["T1","T2"], pred_len 60,
beta = betaFor(0) = 0.6 (ATM bucket).
"""
import json
import os
import sys
import datetime as dt

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
SERVICE_URL = 'http://127.0.0.1:8765'
DATA_ROOT = r'D:\projects\BRAT-Capital\server\modules\ccat_v2\data'
FOLDER = '17_12'
DATE_STR = '2026-12-17'
RUN = '09:26'
COVERS = ['T1', 'T2']
PRED_LEN = 60
LOOKBACK = 400
BETA = 0.6  # betaFor(0) -> ATM bucket

# --- token: read from the BRAT .env (same source the engine uses) -----------
TOKEN = None
env_path = r'D:\projects\BRAT-Capital\server\modules\ccat_v2\.env'
with open(env_path, 'r', encoding='utf-8') as f:
    for line in f:
        if 'DHAN_ACCESS_TOKEN' in line and '=' in line:
            val = line.split('=', 1)[1].strip().strip('"').strip("'")
            if val:
                TOKEN = val
                break
if not TOKEN:
    sys.exit('FATAL: DHAN_ACCESS_TOKEN not found in ' + env_path)
print(f'token loaded (len={len(TOKEN)})')

# --- fetch candles up to 09:26 IST ------------------------------------------
# Dhan epoch seconds are UTC; IST = UTC + 5:30. We ask for the trading-day
# window and keep only candles whose IST time is <= 09:26.
IST = dt.timedelta(hours=5, minutes=30)
CUTOFF_IST = '09:26'

body = {
    'securityId': '25',
    'exchangeSegment': 'IDX_I',
    'instrument': 'INDEX',
    'interval': 1,
    'oi': False,
    # 2-day window: today alone has only ~11 candles by 09:26, so yesterday's
    # tail fills the 400-candle lookback (the intent of kronos-client.ts).
    'fromDate': '2026-12-16 09:15:00',
    'toDate': '2026-12-18 15:30:00',
}
r = requests.post('https://api.dhan.co/v2/charts/intraday',
                  headers={'access-token': TOKEN,
                           'Content-Type': 'application/json',
                           'Accept': 'application/json'},
                  json=body, timeout=60)
if r.status_code != 200:
    sys.exit(f'FATAL: Dhan API HTTP {r.status_code}: {r.text[:300]}')
j = r.json()
opens = j.get('open') or []
if not opens:
    sys.exit('FATAL: no candles returned for today')
print(f'Dhan returned {len(opens)} candles')

ts = j['timestamp']
candles = []
cutoff_dt = dt.datetime(2026, 12, 17, 9, 26)  # today 09:26 IST
for i in range(len(ts)):
    ist_dt = dt.datetime.utcfromtimestamp(ts[i]) + IST
    ist_t = ist_dt.strftime('%H:%M')
    # keep only the trading window, drop post-market strays (e.g. 18:10),
    # and stop at today's 09:26 cutoff (yesterday's full day is kept)
    if ist_t < '09:15' or ist_t > '15:29' or ist_dt > cutoff_dt:
        continue
    candles.append({
        # FULL timestamp (not bare HH:MM): the 2-day lookback spans two days,
        # and the service sorts by timestamp - bare HH:MM would interleave them.
        'ts': ist_dt.strftime('%Y-%m-%d %H:%M'),
        'o': j['open'][i],
        'h': j['high'][i],
        'l': j['low'][i],
        'c': j['close'][i],
        'v': j.get('volume', [0] * len(ts))[i],
        'amount': (j.get('volume', [0] * len(ts))[i] or 0) * j['close'][i],
    })
if len(candles) < 50:
    sys.exit(f'FATAL: only {len(candles)} candles up to {CUTOFF_IST} - too few')
candles = candles[-LOOKBACK:]
print(f'using {len(candles)} candles: {candles[0]["ts"]} .. {candles[-1]["ts"]} '
      f'(last close {candles[-1]["c"]})')
# --- predict -----------------------------------------------------------------
pr = requests.post(f'{SERVICE_URL}/predict',
                   json={'candles': candles, 'pred_len': PRED_LEN},
                   timeout=600)
if pr.status_code != 200:
    sys.exit(f'FATAL: service HTTP {pr.status_code}: {pr.text[:300]}')
pred = pr.json()
if 'error' in pred:
    sys.exit(f'FATAL: service error: {pred["error"]}')

# --- shape into the KronosPrediction contract (kronos-types.ts) --------------
prediction = {
    'generated_at': pred.get('generated_at', ''),
    'run': RUN,
    'covers': COVERS,
    'pred_len': pred.get('pred_len', PRED_LEN),
    'last_close': pred.get('last_close', 0),
    'pred_end_close': pred.get('pred_end_close', 0),
    'pred_change': pred.get('pred_change', 0),
    'direction': pred.get('direction', 'FLAT'),
    'agreement': pred.get('agreement', 0),
    'dispersion': pred.get('dispersion', 0),
    'regime': pred.get('regime', 'CHOP'),
    'path': pred.get('path', {}),
    'beta': BETA,
}

# --- save (append) to data/17_12/kronos-signal.json --------------------------
out_dir = os.path.join(DATA_ROOT, FOLDER)
os.makedirs(out_dir, exist_ok=True)
out_file = os.path.join(out_dir, 'kronos-signal.json')
existing = {'predictions': []}
if os.path.exists(out_file):
    with open(out_file, 'r', encoding='utf-8') as f:
        existing = json.load(f)
existing['predictions'].append(prediction)
with open(out_file, 'w', encoding='utf-8') as f:
    json.dump(existing, f, indent=2)

print(f'SAVED {out_file}')
print(f'  run={RUN} covers={COVERS} direction={prediction["direction"]} '
      f'agreement={prediction["agreement"]} dispersion={prediction["dispersion"]} '
      f'regime={prediction["regime"]} beta={BETA}')
print(f'  last_close={prediction["last_close"]} pred_end_close={prediction["pred_end_close"]} '
      f'pred_change={prediction["pred_change"]}')
