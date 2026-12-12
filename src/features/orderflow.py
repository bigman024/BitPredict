"""Order flow feature derivations built on top of fetch_cvd_daily() output.

All derived features are computed with min_periods = window // 3 to match the
NaN-handling convention in src/features/extended.py and src/features/onchain.py.
No forward-fill — NaN is honest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _zscore(s: pd.Series, window: int) -> pd.Series:
    m = s.rolling(window, min_periods=window // 3).mean()
    sd = s.rolling(window, min_periods=window // 3).std()
    return (s - m) / sd.replace(0, np.nan)


def _pct_rank(s: pd.Series, window: int) -> pd.Series:
    return s.rolling(window, min_periods=window // 3).apply(
        lambda x: float(np.sum(x[:-1] < x[-1])) / max(len(x) - 1, 1),
        raw=True,
    )


def compute_orderflow_features(
    df_cvd: pd.DataFrame,
    df_price: pd.DataFrame,
) -> pd.DataFrame:
    """Add derived order flow features to df_cvd.

    Args:
        df_cvd:   Output of fetch_cvd_daily() — must have 'delta' and 'cvd' columns.
        df_price: Daily OHLCV DataFrame — must have 'close' column.

    Returns:
        Copy of df_cvd with additional feature columns:
            cvd_7d_change          — 7-day diff of cvd
            cvd_30d_change         — 30-day diff of cvd
            delta_zscore_30d       — z-score of delta vs 30d rolling
            delta_pct_rank_90d     — 90d rolling percentile rank of delta (0-1)
            cvd_vs_price_corr_30d  — 30d rolling corr(cvd_pct_change, close_pct_change)
    """
    if df_cvd.empty:
        return df_cvd.copy()

    out = df_cvd.copy()

    # Align price to CVD index (no forward-fill)
    price_idx = df_price.copy()
    if price_idx.index.tz is not None:
        price_idx.index = price_idx.index.tz_localize(None)
    close = price_idx["close"].reindex(out.index)

    if "cvd" in out.columns:
        out["cvd_7d_change"]  = out["cvd"].diff(7)
        out["cvd_30d_change"] = out["cvd"].diff(30)

    if "delta" in out.columns:
        out["delta_zscore_30d"]   = _zscore(out["delta"], 30)
        out["delta_pct_rank_90d"] = _pct_rank(out["delta"], 90)

        if not close.isna().all():
            cvd_ret   = out["cvd"].pct_change()
            price_ret = close.pct_change()
            out["cvd_vs_price_corr_30d"] = cvd_ret.rolling(
                30, min_periods=10
            ).corr(price_ret)

    return out
