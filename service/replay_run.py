#!/usr/bin/env python3
"""Replays a missed Kronos prediction run for TODAY (IST).

Usage:   python service/replay_run.py HH:MM COVER1,COVER2
Example: python service/replay_run.py 11:05 T3,T4

Fetches BN index 1-min candles from Dhan up to the run time (IST), POSTs them
to the local kronos-service, and appends the prediction to the contract file:
  BRAT-Capital/server/modules/ccat_v2/data/<D_M>/kronos-signal.json

Dhan quirks handled (same as kronos-client.ts / gw-combine-logic-v5):
  - exchangeSegment must be "IDX_I" (numeric 0 returns a single junk candle)
  - same-day requests return empty arrays, so toDate is the NEXT day
  - post-market strays (e.g. an 18:10 candle) are filtered out
  - timestamps are sent as FULL "YYYY-MM-DD HH:MM" (the 2-day lookback spans
    two days; bare HH:MM would interleave them in the service's sort)
"""
import json
import os
import sys
import datetime as dt

import requests

SERVICE_URL = 'http://127.0.0.1:8765'
DATA_ROOT = r'D:\projects\BRAT-Capital\server\modules\ccat_v2\data'
PRED_LEN = 60
LOOKBACK = 400
BETA = 0.6  # betaFor(0) -> ATM bucket
IST = dt.timedelta(hours=5, minutes=30)


def load_token() -> str:
    env_path = r'D:\projects\BRAT-Capital\server\modules\ccat_v2\.env'
    with open(env_path, 'r', encoding='utf-8') as f:
        for line in f:
            if 'DHAN_ACCESS_TOKEN' in line and '=' in line:
                val = line.split('=', 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    sys.exit('FATAL: DHAN_ACCESS_TOKEN not found in ' + env_path)


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit('usage: python service/replay_run.py HH:MM T1,T2')
    run = sys.argv[1]
    covers = [c.strip() for c in sys.argv[2].split(',') if c.strip()]
    token = load_token()

    now_ist = dt.datetime.utcnow() + IST
    today = now_ist.date()
    folder = f'{today.day}_{today.month}'
    hh, mm = (int(x) for x in run.split(':'))
    cutoff = dt.datetime.combine(today, dt.time(hh, mm))

    body = {
        'securityId': '25',
        'exchangeSegment': 'IDX_I',
        'instrument': 'INDEX',
        'interval': 1,
        'oi': False,
        'fromDate': f'{today - dt.timedelta(days=1)} 09:15:00',
        'toDate': f'{today + dt.timedelta(days=1)} 15:30:00',
    }
    r = requests.post('https://api.dhan.co/v2/charts/intraday',
                      headers={'access-token': token,
                               'Content-Type': 'application/json',
                               'Accept': 'application/json'},
                      json=body, timeout=60)
    if r.status_code != 200:
        sys.exit(f'FATAL: Dhan API HTTP {r.status_code}: {r.text[:300]}')
    j = r.json()
    ts = j['timestamp']
    if not ts:
        sys.exit('FATAL: no candles returned')

    candles = []
    for i in range(len(ts)):
        d = dt.datetime.utcfromtimestamp(ts[i]) + IST
        hm = d.strftime('%H:%M')
        if hm < '09:15' or hm > '15:29' or d > cutoff:
            continue
        vol = j.get('volume', [0] * len(ts))[i] or 0
        candles.append({
            'ts': d.strftime('%Y-%m-%d %H:%M'),
            'o': j['open'][i], 'h': j['high'][i], 'l': j['low'][i],
            'c': j['close'][i], 'v': vol, 'amount': vol * j['close'][i],
        })
    if len(candles) < 50:
        sys.exit(f'FATAL: only {len(candles)} candles up to {run} - too few')
    candles = candles[-LOOKBACK:]
    print(f'using {len(candles)} candles: {candles[0]["ts"]} .. {candles[-1]["ts"]} '
          f'(last close {candles[-1]["c"]})')

    pr = requests.post(f'{SERVICE_URL}/predict',
                       json={'candles': candles, 'pred_len': PRED_LEN},
                       timeout=600)
    if pr.status_code != 200:
        sys.exit(f'FATAL: service HTTP {pr.status_code}: {pr.text[:300]}')
    pred = pr.json()
    if 'error' in pred:
        sys.exit(f'FATAL: service error: {pred["error"]}')

    prediction = {
        'generated_at': pred.get('generated_at', ''),
        'run': run,
        'covers': covers,
        'pred_len': pred.get('pred_len', PRED_LEN),
        'last_close': pred.get('last_close', 0),
        'pred_end_close': pred.get('pred_end_close', 0),
        'pred_change': pred.get('pred_change', 0),
        'direction': pred.get('direction', 'FLAT'),
        'agreement': pred.get('agreement', 0),
        'dispersion': pred.get('dispersion', 0),
        'regime': pred.get('regime', 'CHOP'),
        'sample_count': pred.get('sample_count'),
        'path': pred.get('path', {}),
        'beta': BETA,
    }

    out_dir = os.path.join(DATA_ROOT, folder)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, 'kronos-signal.json')
    existing = {'predictions': []}
    if os.path.exists(out_file):
        with open(out_file, 'r', encoding='utf-8') as f:
            existing = json.load(f)
    existing['predictions'] = [p for p in existing['predictions'] if p.get('run') != run]
    existing['predictions'].append(prediction)
    existing['predictions'].sort(key=lambda p: p.get('run', ''))
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(existing, f, indent=2)

    print(f'SAVED {out_file}')
    print(f'  run={run} covers={covers} direction={prediction["direction"]} '
          f'agreement={prediction["agreement"]} dispersion={prediction["dispersion"]} '
          f'regime={prediction["regime"]} beta={BETA}')
    print(f'  last_close={prediction["last_close"]} '
          f'pred_end_close={prediction["pred_end_close"]} '
          f'pred_change={prediction["pred_change"]}')


if __name__ == '__main__':
    main()
