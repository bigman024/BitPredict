"""Unit tests for src/stats/descriptive.py using synthetic price data."""

import numpy as np
import pandas as pd
import pytest

from src.stats.descriptive import compute_stats, format_summary


def _make_df(prices: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(prices), freq="D")
    return pd.DataFrame({"close": prices}, index=idx)


@pytest.fixture
def normal_df():
    rng = np.random.default_rng(42)
    prices = rng.normal(loc=50_000, scale=5_000, size=300).tolist()
    return _make_df(prices)


@pytest.fixture
def skewed_df():
    rng = np.random.default_rng(0)
    prices = rng.lognormal(mean=11, sigma=0.5, size=300).tolist()
    return _make_df(prices)


class TestComputeStats:
    def test_n_matches_input(self, normal_df):
        s = compute_stats(normal_df)
        assert s["n"] == len(normal_df)

    def test_mean_and_median_present(self, normal_df):
        s = compute_stats(normal_df)
        assert "mean" in s and "median" in s
        assert s["mean"] > 0 and s["median"] > 0

    def test_percentile_order(self, normal_df):
        s = compute_stats(normal_df)
        p = s["percentiles"]
        assert p["p1"] < p["p5"] < p["p25"] < p["p50"] < p["p75"] < p["p90"] < p["p95"] < p["p99"]

    def test_cv_is_positive(self, normal_df):
        s = compute_stats(normal_df)
        assert s["cv"] > 0

    def test_iqr_positive(self, normal_df):
        s = compute_stats(normal_df)
        assert s["iqr"] > 0

    def test_skewness_right_for_lognormal(self, skewed_df):
        s = compute_stats(skewed_df)
        assert s["skewness"] > 0.5
        assert "right-skewed" in s["shape_label"]

    def test_skewness_near_zero_for_normal(self, normal_df):
        s = compute_stats(normal_df)
        assert abs(s["skewness"]) < 1.0

    def test_outliers_detected_when_present(self):
        prices = [50_000.0] * 298 + [1.0, 500_000.0]
        s = compute_stats(_make_df(prices))
        assert s["outlier_count"] >= 2

    def test_no_outliers_in_tight_data(self):
        prices = list(range(49_000, 51_000, 10))
        s = compute_stats(_make_df(prices))
        assert s["outlier_count"] == 0

    def test_moving_averages_present(self, normal_df):
        s = compute_stats(normal_df)
        assert s["ma_7d"] is not None
        assert s["ma_28d"] is not None
        assert s["ma_200d"] is not None

    def test_ma_200d_none_when_insufficient_data(self):
        s = compute_stats(_make_df([50_000.0] * 50))
        assert s["ma_200d"] is None

    def test_current_price_is_last_close(self, normal_df):
        s = compute_stats(normal_df)
        assert s["current_price"] == pytest.approx(normal_df["close"].iloc[-1])

    def test_custom_price_col(self):
        df = pd.DataFrame({"open": [1.0, 2.0, 3.0], "close": [4.0, 5.0, 6.0]})
        s = compute_stats(df, price_col="open")
        assert s["median"] == pytest.approx(2.0)

    def test_mean_median_gap_pct(self):
        # Construct data where mean >> median
        prices = [10_000.0] * 299 + [1_000_000.0]
        s = compute_stats(_make_df(prices))
        assert s["mean_median_gap_pct"] > 10


class TestFormatSummary:
    def test_returns_string(self, normal_df):
        s = compute_stats(normal_df)
        assert isinstance(format_summary(s), str)

    def test_contains_key_sections(self, normal_df):
        s = compute_stats(normal_df)
        out = format_summary(s)
        for section in ["Central Tendency", "Spread", "Percentiles", "Moving Averages"]:
            assert section in out

    def test_skew_warning_when_gap_large(self):
        prices = [10_000.0] * 299 + [1_000_000.0]
        s = compute_stats(_make_df(prices))
        out = format_summary(s)
        assert "skewed" in out
