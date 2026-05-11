"""ATR-relative and volatility-normalized feature engineering.

All features are computed using only data available at time t (no look-ahead).
The caller is responsible for lagging features by 1 bar before ML training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.indicators import add_indicators


def build_features(df: pd.DataFrame, atr_period: int = 14) -> pd.DataFrame:
    """Add engineered features to an OHLCV DataFrame. Returns a copy.

    Features added:
        atr_dist_ma20    (close - SMA20) / ATR
        atr_dist_ma50    (close - SMA50) / ATR
        rsi_pct_rank     rolling 90-day percentile rank of RSI (0-1)
        vol_ratio        volume / 20-day rolling mean volume
        realized_vol_7d  annualized std of log returns over 7 days
        realized_vol_30d annualized std of log returns over 30 days
        mom_3d / 7d / 14d / 30d  price momentum at each horizon
        hl_ratio         (high - low) / close  -- intrabar range
        close_loc        (close - low) / (high - low)  -- where close sits in bar
        macd_hist_norm   macd_hist / ATR  -- volatility-normalized MACD
        rsi              RSI(14) pass-through
        bb_pct           Bollinger %B pass-through
    """
    out = add_indicators(df, rsi_period=atr_period)  # adds rsi, macd*, bb*, atr
    close = out["close"]
    high = out["high"]
    low = out["low"]
    volume = out["volume"]
    atr = out["atr"]

    # ── Moving averages ───────────────────────────────────────────────────
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()

    # ATR-relative distance from MA
    out["atr_dist_ma20"] = (close - sma20) / atr.replace(0, np.nan)
    out["atr_dist_ma50"] = (close - sma50) / atr.replace(0, np.nan)

    # ── RSI percentile rank (rolling 90-day window) ───────────────────────
    def rolling_pct_rank(series: pd.Series, window: int) -> pd.Series:
        return series.rolling(window).apply(
            lambda x: (x[:-1] < x[-1]).sum() / (len(x) - 1) if len(x) > 1 else 0.5,
            raw=True,
        )

    out["rsi_pct_rank"] = rolling_pct_rank(out["rsi"].fillna(50), 90)

    # ── Volume ratio ──────────────────────────────────────────────────────
    vol_ma20 = volume.rolling(20).mean()
    out["vol_ratio"] = volume / vol_ma20.replace(0, np.nan)

    # ── Realized volatility ───────────────────────────────────────────────
    log_ret = np.log(close / close.shift(1))
    out["realized_vol_7d"] = log_ret.rolling(7).std() * np.sqrt(252)
    out["realized_vol_30d"] = log_ret.rolling(30).std() * np.sqrt(252)

    # ── Momentum at multiple horizons ─────────────────────────────────────
    for n in (3, 7, 14, 30):
        out[f"mom_{n}d"] = close / close.shift(n) - 1

    # ── Intrabar structure ────────────────────────────────────────────────
    out["hl_ratio"] = (high - low) / close.replace(0, np.nan)
    bar_range = (high - low).replace(0, np.nan)
    out["close_loc"] = (close - low) / bar_range

    # ── Volatility-normalized MACD ────────────────────────────────────────
    out["macd_hist_norm"] = out["macd_hist"] / atr.replace(0, np.nan)

    return out


# Canonical list of ML feature columns (used by trainer and evaluator).
# 'atr' (raw dollar ATR) was removed permanently in May 2026: it caused cosine similarity to
# cluster 2024-era analogs (ATR ~$3,000 vs 2019 ~$300), inflating measured BUY accuracy from
# a true ~56% to an apparent 64.9%. ATR is still computed internally for normalization but
# must not be used as a standalone similarity feature.
FEATURE_COLS: list[str] = [
    "atr_dist_ma20",
    "atr_dist_ma50",
    "rsi_pct_rank",
    "vol_ratio",
    "realized_vol_7d",
    "realized_vol_30d",
    "mom_3d",
    "mom_7d",
    "mom_14d",
    "mom_30d",
    "hl_ratio",
    "close_loc",
    "macd_hist_norm",
    "rsi",
    "bb_pct",
    "regime_encoded",  # added by regime.py; 0-3 integer
]
