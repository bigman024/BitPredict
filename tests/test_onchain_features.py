"""Unit tests for on-chain feature engineering and signal generation."""

import numpy as np
import pandas as pd
import pytest

from src.features.onchain import build_onchain_features
from src.signals.onchain_signal import (
    BUY_SIGNAL,
    NEUTRAL_SIGNAL,
    SELL_SIGNAL,
    OnchainParams,
    compute_accumulation_score,
    generate_onchain_signals,
)


# ── Synthetic data helpers ────────────────────────────────────────────────────

def _make_price(n: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 50_000 + rng.normal(0, 2_000, n).cumsum()
    close = close.clip(min=1_000)
    idx = pd.date_range("2022-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "open": close,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "volume": rng.integers(1_000, 5_000, n).astype(float),
    }, index=idx)


def _make_onchain(price_df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(price_df)
    idx = price_df.index
    return pd.DataFrame({
        "active_addresses": rng.integers(500_000, 1_200_000, n).astype(float),
        "tx_count":         rng.integers(200_000, 400_000, n).astype(float),
        "hash_rate":        rng.uniform(200e18, 600e18, n),
        "mempool_bytes":    rng.uniform(1e6, 50e6, n),
        "fees_usd":         rng.uniform(1e6, 30e6, n),
        "output_volume_btc": rng.uniform(1e4, 1e6, n),
        "btc_volume_cg":    rng.uniform(1e9, 5e10, n),
        "nvt_adj":          rng.uniform(10, 100, n),
    }, index=idx)


# ── build_onchain_features ────────────────────────────────────────────────────

class TestBuildOnchainFeatures:
    def test_returns_dataframe_with_price_index(self):
        price = _make_price()
        oc = _make_onchain(price)
        out = build_onchain_features(price, oc)
        assert isinstance(out, pd.DataFrame)
        assert out.index.equals(price.index)

    def test_expected_columns_present(self):
        price = _make_price()
        oc = _make_onchain(price)
        out = build_onchain_features(price, oc)
        expected = [
            "active_addresses_zscore_30d",
            "active_addresses_zscore_365d",
            "tx_volume_to_price_ratio_zscore",
            "nvt_ratio_zscore",
            "hash_rate_change_30d",
            "mempool_pressure_zscore",
            "tx_velocity_zscore",
            "fees_zscore_30d",
            "price_to_volume_divergence_30d",
            "addresses_per_transaction_30d",
        ]
        for col in expected:
            assert col in out.columns, f"Missing column: {col}"

    def test_constant_active_addresses_zscore_is_nan(self):
        """Constant input → std=0 → z-score is NaN (avoids 0/0 artefacts)."""
        price = _make_price(n=200)
        oc = _make_onchain(price)
        oc["active_addresses"] = 1_000_000.0  # constant — std=0
        out = build_onchain_features(price, oc)
        # _zscore replaces zero std with NaN, so the whole column should be NaN
        assert out["active_addresses_zscore_30d"].isna().all()

    def test_nan_handling_early_rows(self):
        """First rows should be NaN until rolling window fills (min_periods = window//3)."""
        price = _make_price(n=200)
        oc = _make_onchain(price)
        out = build_onchain_features(price, oc)
        # 30d window → min_periods = 10; first 9 rows should be NaN
        first_9 = out["active_addresses_zscore_30d"].iloc[:9]
        assert first_9.isna().all(), "Expected NaN for first rows before min_periods"
        # Row at index 10+ should have some non-NaN values
        assert out["active_addresses_zscore_30d"].iloc[10:].notna().any()

    def test_price_vol_divergence_bounded(self):
        """Correlation output must be in [-1, 1]."""
        price = _make_price(n=200)
        oc = _make_onchain(price)
        out = build_onchain_features(price, oc)
        col = out["price_to_volume_divergence_30d"].dropna()
        assert (col >= -1.0 - 1e-9).all()
        assert (col <= 1.0 + 1e-9).all()

    def test_empty_onchain_returns_empty_features(self):
        price = _make_price(n=50)
        out = build_onchain_features(price, pd.DataFrame())
        assert isinstance(out, pd.DataFrame)
        assert len(out) == len(price)
        assert out.columns.tolist() == []

    def test_missing_columns_handled_gracefully(self):
        """If on-chain only has some columns, the rest are simply absent."""
        price = _make_price(n=100)
        oc = pd.DataFrame(
            {"active_addresses": np.random.uniform(5e5, 1e6, 100)},
            index=price.index,
        )
        out = build_onchain_features(price, oc)
        assert "active_addresses_zscore_30d" in out.columns
        assert "nvt_ratio_zscore" not in out.columns


# ── compute_accumulation_score ────────────────────────────────────────────────

class TestComputeAccumulationScore:
    def test_returns_series_with_correct_index(self):
        price = _make_price()
        oc = _make_onchain(price)
        feat = build_onchain_features(price, oc)
        params = OnchainParams()
        score = compute_accumulation_score(feat, params)
        assert isinstance(score, pd.Series)
        assert score.index.equals(feat.index)

    def test_score_nan_for_all_nan_features(self):
        """If all feature columns are NaN, score should be NaN."""
        price = _make_price(n=50)
        feat = pd.DataFrame(index=price.index)  # no feature columns
        params = OnchainParams()
        score = compute_accumulation_score(feat, params)
        assert score.isna().all()


# ── generate_onchain_signals ─────────────────────────────────────────────────

class TestGenerateOnchainSignals:
    def test_output_columns_present(self):
        price = _make_price()
        oc = _make_onchain(price)
        out = generate_onchain_signals(price, oc)
        assert "signal" in out.columns
        assert "accumulation_score" in out.columns
        assert "rationale" in out.columns

    def test_signal_values_valid(self):
        price = _make_price()
        oc = _make_onchain(price)
        out = generate_onchain_signals(price, oc)
        assert set(out["signal"].unique()).issubset({BUY_SIGNAL, SELL_SIGNAL, NEUTRAL_SIGNAL})

    def test_row_count_unchanged(self):
        price = _make_price()
        oc = _make_onchain(price)
        out = generate_onchain_signals(price, oc)
        assert len(out) == len(price)

    def test_buy_signal_fires_above_threshold(self):
        """Craft feature DataFrame where score is clearly > buy_threshold."""
        price = _make_price(n=200)
        idx = price.index

        # Set all accumulation features to strong positive values
        feat_override = pd.DataFrame({
            "active_addresses_zscore_30d":      [3.0] * 200,
            "active_addresses_zscore_365d":     [3.0] * 200,
            "tx_volume_to_price_ratio_zscore":  [3.0] * 200,
            "nvt_ratio_zscore":                 [-3.0] * 200,  # low NVT = accumulation
            "hash_rate_change_30d":             [0.5] * 200,
            "price_to_volume_divergence_30d":   [0.8] * 200,
            "tx_velocity_zscore":               [-3.0] * 200,  # low velocity = accumulation
        }, index=idx)

        params = OnchainParams(buy_threshold=1.5)
        score = compute_accumulation_score(feat_override, params)
        # Expected: 3*0.20 + 3*0.15 + 3*0.20 + (-3)*(-0.15) + 0.5*0.10 + 0.8*0.10 + (-3)*(-0.10)
        # = 0.60 + 0.45 + 0.60 + 0.45 + 0.05 + 0.08 + 0.30 = 2.53 — well above 1.5
        assert score.dropna().iloc[0] > 1.5

    def test_sell_signal_fires_below_threshold(self):
        """Craft feature DataFrame where score is clearly < sell_threshold."""
        price = _make_price(n=200)
        idx = price.index

        feat_override = pd.DataFrame({
            "active_addresses_zscore_30d":      [-3.0] * 200,
            "active_addresses_zscore_365d":     [-3.0] * 200,
            "tx_volume_to_price_ratio_zscore":  [-3.0] * 200,
            "nvt_ratio_zscore":                 [3.0] * 200,   # high NVT = distribution
            "hash_rate_change_30d":             [-0.5] * 200,
            "price_to_volume_divergence_30d":   [-0.8] * 200,
            "tx_velocity_zscore":               [3.0] * 200,   # high velocity = distribution
        }, index=idx)

        params = OnchainParams(sell_threshold=-1.5)
        score = compute_accumulation_score(feat_override, params)
        assert score.dropna().iloc[0] < -1.5

    def test_neutral_default_mid_range(self):
        """Zero-valued features should produce score near 0 → NEUTRAL."""
        price = _make_price(n=200)
        idx = price.index

        feat_zero = pd.DataFrame({
            "active_addresses_zscore_30d":     [0.0] * 200,
            "active_addresses_zscore_365d":    [0.0] * 200,
            "tx_volume_to_price_ratio_zscore": [0.0] * 200,
            "nvt_ratio_zscore":                [0.0] * 200,
            "hash_rate_change_30d":            [0.0] * 200,
            "price_to_volume_divergence_30d":  [0.0] * 200,
            "tx_velocity_zscore":              [0.0] * 200,
        }, index=idx)

        params = OnchainParams(buy_threshold=1.5, sell_threshold=-1.5)
        score = compute_accumulation_score(feat_zero, params)
        assert (score.dropna().abs() < 0.01).all()
