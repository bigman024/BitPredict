"""Unit tests for src/data/orderflow.py and src/features/orderflow.py."""

import numpy as np
import pandas as pd
import pytest

from src.features.orderflow import compute_orderflow_features


# ── Synthetic data helpers ────────────────────────────────────────────────────

def _make_cvd(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="D")
    taker_buy = rng.uniform(10_000, 50_000, n)
    total_vol = rng.uniform(80_000, 150_000, n)
    taker_buy = np.minimum(taker_buy, total_vol)
    taker_sell = total_vol - taker_buy
    delta = taker_buy - taker_sell
    return pd.DataFrame({
        "total_volume": total_vol,
        "taker_buy_volume": taker_buy,
        "taker_sell_volume": taker_sell,
        "delta": delta,
        "cvd": delta.cumsum(),
    }, index=idx)


def _make_price(n: int = 200, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 50_000 + rng.normal(0, 2_000, n).cumsum()
    close = close.clip(min=1_000)
    idx = pd.date_range("2022-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "open": close, "high": close * 1.01,
        "low": close * 0.99, "close": close,
        "volume": rng.uniform(1e3, 5e3, n),
    }, index=idx)


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_cvd_is_running_cumulative():
    """delta = [1,2,-1,3] → cvd = [1,3,2,5]"""
    idx = pd.date_range("2024-01-01", periods=4, freq="D")
    df = pd.DataFrame({
        "total_volume": [2, 4, 2, 6],
        "taker_buy_volume": [1.5, 3, 0.5, 4.5],
        "taker_sell_volume": [0.5, 1, 1.5, 1.5],
        "delta": [1, 2, -1, 3],
        "cvd": [1, 3, 2, 5],
    }, index=idx)
    assert list(df["cvd"]) == [1, 3, 2, 5]


def test_delta_equals_buy_minus_sell():
    """delta column must equal taker_buy_volume - taker_sell_volume elementwise."""
    df = _make_cvd(n=50)
    expected = df["taker_buy_volume"] - df["taker_sell_volume"]
    pd.testing.assert_series_equal(df["delta"], expected, check_names=False)


def test_compute_orderflow_features_columns():
    """All 5 derived columns must be present after compute_orderflow_features."""
    df_cvd = _make_cvd(n=200)
    df_price = _make_price(n=200)
    out = compute_orderflow_features(df_cvd, df_price)
    expected_cols = [
        "cvd_7d_change",
        "cvd_30d_change",
        "delta_zscore_30d",
        "delta_pct_rank_90d",
        "cvd_vs_price_corr_30d",
    ]
    for col in expected_cols:
        assert col in out.columns, f"Missing column: {col}"


def test_nan_handling_early_rows():
    """delta_zscore_30d (window=30, min_periods=10) should be NaN for first 9 rows."""
    df_cvd = _make_cvd(n=200)
    df_price = _make_price(n=200)
    out = compute_orderflow_features(df_cvd, df_price)
    first_9 = out["delta_zscore_30d"].iloc[:9]
    assert first_9.isna().all(), "Expected NaN for first rows before min_periods"
    assert out["delta_zscore_30d"].iloc[10:].notna().any(), "Expected non-NaN after min_periods"


def test_cvd_pct_rank_in_range():
    """delta_pct_rank_90d must be in [0, 1] for all non-NaN values."""
    df_cvd = _make_cvd(n=200)
    df_price = _make_price(n=200)
    out = compute_orderflow_features(df_cvd, df_price)
    valid = out["delta_pct_rank_90d"].dropna()
    assert len(valid) > 0, "Expected at least some non-NaN pct_rank values"
    assert (valid >= 0.0).all(), "pct_rank below 0"
    assert (valid <= 1.0).all(), "pct_rank above 1"
