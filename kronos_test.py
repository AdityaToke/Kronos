# -*- coding: utf-8 -*-
"""
kronos_test.py - Minimal smoke test of Kronos on this machine.

Loads Kronos-small + tokenizer from HuggingFace, feeds synthetic 1-min
OHLCV candles (mimicking BankNifty 1-min data), and predicts the next 30
candles. Verifies the whole stack works locally (CPU) before we wire it
into CCAT v2.
"""
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd


def make_fake_1min(n=450, base=52000.0):
    """Synthetic BankNifty-like 1-min candles: random walk with drift."""
    rng = np.random.default_rng(42)
    steps = rng.normal(0, 8.0, n) + 0.5  # slight upward drift
    close = base + np.cumsum(steps)
    open_ = np.roll(close, 1); open_[0] = base
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 4, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 4, n))
    vol = rng.integers(50_000, 200_000, n).astype(float)
    ts = pd.date_range("2026-12-14 09:15", periods=n, freq="1min")
    return pd.DataFrame({"timestamps": ts, "open": open_, "high": high,
                         "low": low, "close": close, "volume": vol,
                         "amount": vol * close})


def main():
    print("[1/4] importing model module ...")
    from model import Kronos, KronosTokenizer, KronosPredictor

    print("[2/4] loading tokenizer + Kronos-small from HuggingFace ...")
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small")

    print("[3/4] instantiating predictor (cpu) ...")
    predictor = KronosPredictor(model, tokenizer, device="cpu", max_context=512)

    df = make_fake_1min()
    lookback, pred_len = 400, 30
    x_df = df.loc[:lookback - 1, ["open", "high", "low", "close", "volume", "amount"]]
    x_ts = df.loc[:lookback - 1, "timestamps"]
    y_ts = df.loc[lookback:lookback + pred_len - 1, "timestamps"]

    print(f"[4/4] predicting {pred_len} candles from {lookback} lookback ...")
    pred = predictor.predict(df=x_df, x_timestamp=x_ts, y_timestamp=y_ts,
                             pred_len=pred_len, T=1.0, top_p=0.9,
                             sample_count=1, verbose=False)

    print("\n=== PREDICTION HEAD ===")
    print(pred.head())
    last_close = x_df["close"].iloc[-1]
    print(f"\nlast close: {last_close:.2f}")
    print(f"pred close range: {pred['close'].min():.2f} .. {pred['close'].max():.2f}")
    print(f"pred end close:   {pred['close'].iloc[-1]:.2f} "
          f"({(pred['close'].iloc[-1] / last_close - 1) * 100:+.2f}%)")
    print("\nSMOKE TEST OK")


if __name__ == "__main__":
    main()
