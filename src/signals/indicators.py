from __future__ import annotations

import numpy as np
import pandas as pd


def add_indicators(
    df: pd.DataFrame,
    rsi_period: int = 14,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal_period: int = 9,
    bb_period: int = 20,
    bb_std: float = 2.0,
) -> pd.DataFrame:
    """Return a copy of df with RSI, MACD, Bollinger Bands, and ATR columns added."""
    out = df.copy()
    close = out["close"]
    high = out["high"]
    low = out["low"]

    # RSI — Wilder smoothing
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / rsi_period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["rsi"] = 100 - (100 / (1 + rs))

    # MACD
    ema_fast = close.ewm(span=macd_fast, adjust=False).mean()
    ema_slow = close.ewm(span=macd_slow, adjust=False).mean()
    out["macd"] = ema_fast - ema_slow
    out["macd_signal"] = out["macd"].ewm(span=macd_signal_period, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    # Bollinger Bands
    sma = close.rolling(bb_period).mean()
    std = close.rolling(bb_period).std(ddof=0)
    out["bb_mid"] = sma
    out["bb_upper"] = sma + bb_std * std
    out["bb_lower"] = sma - bb_std * std
    band_width = out["bb_upper"] - out["bb_lower"]
    out["bb_pct"] = (close - out["bb_lower"]) / band_width.replace(0, np.nan)

    # ATR(14) — Wilder smoothing (ATR period fixed; not a signal param)
    tr = pd.concat(
        [
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    return out
