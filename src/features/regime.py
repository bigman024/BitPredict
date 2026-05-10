"""Rule-based regime classifier. Inspectable, no ML.

Regimes:
    high_vol   — realized 7d vol > 90th pct of its trailing 90-day distribution
    trend_up   — ADX > 25, close > SMA200, SMA50 slope positive
    trend_down — ADX > 25, close < SMA200, SMA50 slope negative
    choppy     — everything else (low trend strength, range-bound)

Priority: high_vol > trend_up > trend_down > choppy
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_REGIME_INT = {"high_vol": 0, "trend_up": 1, "trend_down": 2, "choppy": 3}
_REGIME_LABEL = {v: k for k, v in _REGIME_INT.items()}


def _compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Compute ADX using Wilder smoothing — pure pandas, no ta-lib."""
    up_move = high.diff()
    down_move = -low.diff()

    pos_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    neg_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    tr = pd.concat(
        [(high - low), (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1
    ).max(axis=1)

    atr_w = tr.ewm(alpha=1 / period, adjust=False).mean()
    pos_di = 100 * pos_dm.ewm(alpha=1 / period, adjust=False).mean() / atr_w.replace(0, np.nan)
    neg_di = 100 * neg_dm.ewm(alpha=1 / period, adjust=False).mean() / atr_w.replace(0, np.nan)

    dx = 100 * (pos_di - neg_di).abs() / (pos_di + neg_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / period, adjust=False).mean()
    return adx


def add_regime(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'regime' (str) and 'regime_encoded' (int 0-3) columns. Returns copy."""
    out = df.copy()
    close = out["close"]
    high = out["high"]
    low = out["low"]

    # Realized 7d vol and its 90-day rolling 90th percentile
    log_ret = np.log(close / close.shift(1))
    rvol_7d = log_ret.rolling(7).std() * np.sqrt(252)
    rvol_thresh = rvol_7d.rolling(90).quantile(0.90)
    high_vol_mask = rvol_7d > rvol_thresh

    # ADX(14) and directional indicators
    adx = _compute_adx(high, low, close)
    strong_trend = adx > 25

    # SMA200 and SMA50 slope
    sma200 = close.rolling(200).mean()
    sma50 = close.rolling(50).mean()
    sma50_slope = sma50.diff(5)  # 5-bar slope for smoothness

    above_200 = close > sma200
    sma50_up = sma50_slope > 0

    regime = pd.Series("choppy", index=out.index, dtype=str)
    regime[strong_trend & above_200 & sma50_up] = "trend_up"
    regime[strong_trend & ~above_200 & ~sma50_up] = "trend_down"
    regime[high_vol_mask] = "high_vol"  # overrides trend labels (priority)

    out["regime"] = regime
    out["regime_encoded"] = regime.map(_REGIME_INT).fillna(3).astype(int)

    return out


def regime_distribution(df: pd.DataFrame) -> dict[str, float]:
    """Return fraction of bars in each regime."""
    counts = df["regime"].value_counts(normalize=True)
    return {r: round(float(counts.get(r, 0.0)), 3) for r in _REGIME_INT}
