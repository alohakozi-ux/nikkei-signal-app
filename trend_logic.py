"""
Trend-following (順張り) buy signal, judged on the latest daily bar.

Rule "B" from the backtest (same formulas as backtest_compare.py):
  - close is above the highest High of the previous 20 days (20-day breakout)
  - volume is at least 2.0x the average of the previous 20 days
  - close is above the 25-day moving average
"""

import pandas as pd

BREAKOUT_WINDOW = 20
VOLUME_WINDOW = 20
VOLUME_TH = 2.0
MA_WINDOW = 25
MIN_BARS = 30


def judge_trend_signal(df: pd.DataFrame):
    """Return a dict (type, price, volume_ratio, high20) if the latest bar is a signal, else None."""
    if len(df) < MIN_BARS or not all(c in df.columns for c in ("Close", "High", "Volume")):
        return None
    close, high, vol = df["Close"], df["High"], df["Volume"]

    high20 = high.rolling(BREAKOUT_WINDOW).max().shift(1).iloc[-1]
    vol_avg = vol.rolling(VOLUME_WINDOW).mean().shift(1).iloc[-1]
    ma25 = close.rolling(MA_WINDOW).mean().iloc[-1]
    last_close, last_vol = close.iloc[-1], vol.iloc[-1]

    if pd.isna(high20) or pd.isna(vol_avg) or pd.isna(ma25) or vol_avg <= 0:
        return None
    vol_ratio = last_vol / vol_avg
    if last_close > high20 and vol_ratio >= VOLUME_TH and last_close > ma25:
        return {
            "type": "BUY",
            "price": round(float(last_close), 1),
            "volume_ratio": round(float(vol_ratio), 1),
            "high20": round(float(high20), 1),
        }
    return None
