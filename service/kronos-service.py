#!/usr/bin/env python3
# ============================================================================
# kronos-service.py — the always-on Kronos prediction service.
#
# RUNS ON: the inference box (t3.large / your laptop). Model loads ONCE at
# startup and stays warm in RAM (pm2 keeps it alive).
#
# ENDPOINT: POST /predict
#   Request:  { "candles": [ {ts,o,h,l,c,v[,amount]}, ... ~400 rows ],
#               "pred_len": 60 }
#   Response: { "generated_at", "pred_len", "agreement", "dispersion",
#               "regime", "sample_count", "path": { ...averaged OHLC path... } }
#
# The averaged "path" is the mean of SAMPLE_COUNT independently sampled
# imagined futures. Gate 1 (chop) reads agreement/dispersion; Gate 2
# (reachability) walks the path. Env knobs:
#   KRONOS_SAMPLE_COUNT   (default 3) - more samples = better stats, slower
#   KRONOS_TORCH_THREADS  (default 0 = torch default; measured: raising it on
#                          the 8-core box did NOT help - leave at 0)
#
# RUN:  pm2 start ecosystem-inference.config.js   (or: python kronos-service.py)
# ============================================================================
import os
import sys
import datetime as dt
from typing import List, Dict

import numpy as np
import pandas as pd
from flask import Flask, request, jsonify

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import Kronos, KronosTokenizer, KronosPredictor  # noqa: E402

# ------------------------------------------------------------------ config --
MODEL_ID = os.environ.get('KRONOS_MODEL_ID', 'NeoQuasar/Kronos-small')
TOKENIZER_ID = os.environ.get('KRONOS_TOKENIZER_ID', 'NeoQuasar/Kronos-Tokenizer-base')
DEVICE = os.environ.get('KRONOS_DEVICE', 'cpu')
MAX_CONTEXT = 512
LOOKBACK = 400
SAMPLE_COUNT = int(os.environ.get('KRONOS_SAMPLE_COUNT', '3'))
TEMPERATURE = 1.0
TOP_P = 0.9
PORT = int(os.environ.get('KRONOS_PORT', '8765'))

# CPU INFERENCE SPEED (measured on the 8-core CPU box, 60-min horizon):
#   sample_count=1 -> ~28s, sample_count=3 -> ~91s, sample_count=5 -> ~157-194s
# 3 samples is the sweet spot for the 1-2 min budget; raise via env on GPU.
_torch_threads = int(os.environ.get('KRONOS_TORCH_THREADS', '0'))
if DEVICE == 'cpu' and _torch_threads > 0:
    import torch
    torch.set_num_threads(_torch_threads)

app = Flask(__name__)
_predictor = None         # warm model handle


# ------------------------------------------------------------- model load --
def get_predictor() -> KronosPredictor:
    global _predictor
    if _predictor is None:
        print(f'[kronos-service] loading tokenizer {TOKENIZER_ID} ...')
        tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_ID)
        print(f'[kronos-service] loading model {MODEL_ID} ...')
        model = Kronos.from_pretrained(MODEL_ID)
        _predictor = KronosPredictor(model, tokenizer, device=DEVICE,
                                     max_context=MAX_CONTEXT)
        print('[kronos-service] model WARM')
    return _predictor


# ------------------------------------------------------------- timestamps --
def future_1min_timestamps(last_ts: pd.Timestamp, n: int) -> pd.Series:
    """Next n 1-min market timestamps after last_ts, skipping the non-market
    window (15:30 -> next 09:15 next weekday). Simple and good enough: the
    model only needs a monotonic minute grid."""
    out = []
    cur = last_ts
    while len(out) < n:
        cur = cur + pd.Timedelta(minutes=1)
        h, m, wd = cur.hour, cur.minute, cur.weekday()
        if wd >= 5:
            # jump to next Monday 09:15
            days_ahead = 7 - wd
            cur = (cur + pd.Timedelta(days=days_ahead)).normalize() + pd.Timedelta(hours=9, minutes=15)
            continue
        if h >= 15 and m >= 30:
            cur = (cur + pd.Timedelta(days=1)).normalize() + pd.Timedelta(hours=9, minutes=15)
            continue
        if h < 9 or (h == 9 and m < 15):
            cur = cur.normalize() + pd.Timedelta(hours=9, minutes=15)
            continue
        out.append(cur)
    return pd.Series(out)


# ------------------------------------------------------------- prediction --
def run_prediction(candles: List[Dict], pred_len: int) -> Dict:
    df = pd.DataFrame(candles)
    # Accept BOTH client formats:
    #   - 7 columns: ts,o,h,l,c,v,amount (kronos-client.ts / finetune format)
    #   - 6 columns: ts,o,h,l,c,v (older clients; amount derived as v*c)
    if len(df.columns) == 6:
        df.columns = ['timestamps', 'open', 'high', 'low', 'close', 'volume']
        df['amount'] = df['volume'] * df['close']
    else:
        df.columns = ['timestamps', 'open', 'high', 'low', 'close', 'volume', 'amount']
    df['timestamps'] = pd.to_datetime(df['timestamps'])
    df = df.sort_values('timestamps').reset_index(drop=True)

    if len(df) < 50:
        raise ValueError(f'need at least 50 candles, got {len(df)}')

    x_df = df.tail(min(LOOKBACK, MAX_CONTEXT))[
        ['open', 'high', 'low', 'close', 'volume', 'amount']]
    x_ts = x_df.index.to_series()  # placeholder; real timestamps below
    x_ts = df.tail(len(x_df))['timestamps'].reset_index(drop=True)
    y_ts = future_1min_timestamps(df['timestamps'].iloc[-1], pred_len)

    predictor = get_predictor()
    pred = predictor.predict(
        df=x_df.reset_index(drop=True),
        x_timestamp=x_ts,
        y_timestamp=y_ts,
        pred_len=pred_len,
        T=TEMPERATURE,
        top_p=TOP_P,
        sample_count=SAMPLE_COUNT,
        verbose=False,
    )

    # pred: DataFrame indexed by y_timestamp with averaged columns, OR a dict
    # of frames when sample_count > 1 depending on repo version. We handle the
    # averaged frame (repo default) and derive path stats from it, plus keep
    # the full path for Gate 2 walking.
    last_close = float(x_df['close'].iloc[-1])
    closes = pred['close'].astype(float).values
    highs = pred['high'].astype(float).values
    lows = pred['low'].astype(float).values

    end_close = float(closes[-1])
    change = end_close - last_close
    direction = 'UP' if change > 0 else ('DOWN' if change < 0 else 'FLAT')

    # Dispersion: total range of the predicted close path (index points).
    dispersion = float(np.max(closes) - np.min(closes))
    # Normalized against last close (percent-ish scale for BN ~52000).
    dispersion_pct = dispersion / last_close * 100.0

    # Agreement proxy (single averaged path): how monotonic/decisive the path
    # is. |change| large relative to dispersion = decisive trend.
    decisiveness = abs(change) / dispersion if dispersion > 0 else 0.0
    agreement = round(min(1.0, decisiveness * 2.0), 2)

    regime = 'TREND' if (agreement >= 0.6 and dispersion_pct < 1.0) else 'CHOP'

    return {
        'generated_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'pred_len': pred_len,
        'last_close': round(last_close, 2),
        'pred_end_close': round(end_close, 2),
        'pred_change': round(change, 2),
        'direction': direction,
        'agreement': agreement,
        'dispersion': round(dispersion, 2),
        'regime': regime,
        'sample_count': SAMPLE_COUNT,
        'path': {
            'timestamps': [str(t) for t in pred.index],
            'open': [round(float(v), 2) for v in pred['open']],
            'high': [round(float(v), 2) for v in pred['high']],
            'low': [round(float(v), 2) for v in pred['low']],
            'close': [round(float(v), 2) for v in pred['close']],
        },
    }


# ------------------------------------------------------------------ routes --
@app.route('/health', methods=['GET'])
def health():
    return jsonify({'ok': True, 'model_loaded': _predictor is not None})


@app.route('/predict', methods=['POST'])
def predict():
    try:
        body = request.get_json(force=True)
        candles = body.get('candles')
        pred_len = int(body.get('pred_len', 60))
        if not candles:
            return jsonify({'error': 'candles missing'}), 400
        result = run_prediction(candles, pred_len)
        return jsonify(result)
    except Exception as e:  # never crash the service on one bad request
        print(f'[kronos-service] predict error: {e}')
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print('[kronos-service] warming model at startup ...')
    get_predictor()
    app.run(host='0.0.0.0', port=PORT, threaded=False)
