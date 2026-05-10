"""Tests for the historical analog matcher."""

import numpy as np
import pandas as pd
import pytest

from src.analogs.matcher import find_analogs

# Disable time-gap and lower min_analogs for unit tests — we test matching logic,
# not the calibration-driven filtering defaults.
_TEST_KWARGS = dict(min_time_gap_days=0, min_analogs=5)


def _make_df(n: int = 120) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    rng = np.random.default_rng(42)
    close = 10_000 + np.cumsum(rng.normal(0, 100, n))
    df = pd.DataFrame(
        {
            "open": close * 0.99,
            "high": close * 1.01,
            "low": close * 0.98,
            "close": close,
            "volume": rng.uniform(1e6, 1e7, n),
            "feat_a": rng.standard_normal(n),
            "feat_b": rng.standard_normal(n),
        },
        index=idx,
    )
    df.index.name = "datetime"
    return df


FEATURE_COLS = ["feat_a", "feat_b"]


def test_returns_dataframe():
    df = _make_df(100)
    result = find_analogs(df, FEATURE_COLS, n_analogs=5, outcome_horizons=[7], **_TEST_KWARGS)
    assert isinstance(result, pd.DataFrame)


def test_correct_columns():
    df = _make_df(100)
    result = find_analogs(df, FEATURE_COLS, n_analogs=5, outcome_horizons=[7, 14], **_TEST_KWARGS)
    for col in ["analog_date", "similarity", "outcome_7d", "outcome_14d"]:
        assert col in result.columns


def test_n_analogs_limit():
    df = _make_df(200)
    result = find_analogs(df, FEATURE_COLS, n_analogs=10, **_TEST_KWARGS)
    assert len(result) <= 10


def test_similarity_range():
    df = _make_df(200)
    result = find_analogs(df, FEATURE_COLS, n_analogs=5, **_TEST_KWARGS)
    if not result.empty:
        assert (result["similarity"] <= 1.0 + 1e-9).all()
        assert (result["similarity"] >= -1.0 - 1e-9).all()


def test_no_future_leakage():
    """Analog dates must be earlier than the lookback window."""
    df = _make_df(200)
    result = find_analogs(df, FEATURE_COLS, lookback_days=21, outcome_horizons=[21], **_TEST_KWARGS)
    if not result.empty:
        cutoff = df.index[-(21 + 1)]
        assert (result["analog_date"] <= cutoff).all()


def test_short_df_returns_empty():
    df = _make_df(20)
    result = find_analogs(df, FEATURE_COLS, lookback_days=30, outcome_horizons=[21], **_TEST_KWARGS)
    assert result.empty


def test_missing_feature_cols_ignored():
    # Nonexistent cols are silently dropped — must not raise
    df = _make_df(200)
    result = find_analogs(df, ["feat_a", "nonexistent"], n_analogs=5, **_TEST_KWARGS)
    assert isinstance(result, pd.DataFrame)


def test_time_gap_excludes_recent():
    """With a large time gap, recent analogs should be excluded."""
    df = _make_df(800)  # 800-day span
    result_gapped = find_analogs(df, FEATURE_COLS, n_analogs=5,
                                  min_time_gap_days=365, min_analogs=5)
    result_no_gap = find_analogs(df, FEATURE_COLS, n_analogs=5,
                                  min_time_gap_days=0, min_analogs=5)
    # With a year gap, analogs must be older
    if not result_gapped.empty:
        query_first_date = df.index[-30]  # default lookback_days=30
        cutoff = query_first_date - pd.Timedelta(days=365)
        assert (result_gapped["analog_date"] <= cutoff).all()


def test_min_analogs_gate_returns_empty():
    """If fewer than min_analogs qualify, return empty DataFrame."""
    df = _make_df(100)
    # Require 50 analogs from a 100-bar df — impossible
    result = find_analogs(df, FEATURE_COLS, n_analogs=5, min_analogs=50, min_time_gap_days=0)
    assert result.empty
