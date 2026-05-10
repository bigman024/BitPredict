"""Unit tests for src/signals/generator.py."""

import numpy as np
import pandas as pd
import pytest

from src.signals.generator import (
    BB_BUY_PCT,
    BB_SELL_PCT,
    MIN_CONFLUENCE,
    RSI_BUY_THRESHOLD,
    RSI_SELL_THRESHOLD,
    generate_signals,
)


def _make_ohlcv(n: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 60_000 + rng.normal(0, 3_000, n).cumsum()
    close = close.clip(min=1_000)
    high = close + abs(rng.normal(0, 500, n))
    low = close - abs(rng.normal(0, 500, n))
    open_ = close + rng.normal(0, 200, n)
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)


@pytest.fixture
def df():
    return _make_ohlcv()


class TestGenerateSignals:
    def test_signal_column_present(self, df):
        out = generate_signals(df)
        assert "signal" in out.columns

    def test_signal_values_valid(self, df):
        out = generate_signals(df)
        assert set(out["signal"].unique()).issubset({"BUY", "SELL", "HOLD"})

    def test_signal_strength_range(self, df):
        out = generate_signals(df)
        assert out["signal_strength"].between(0, 3).all()

    def test_rationale_is_string(self, df):
        out = generate_signals(df)
        assert out["rationale"].apply(lambda x: isinstance(x, str)).all()

    def test_hold_has_empty_rationale(self, df):
        out = generate_signals(df)
        holds = out[out["signal"] == "HOLD"]
        assert (holds["rationale"] == "—").all()

    def test_buy_strength_at_least_min_confluence(self, df):
        out = generate_signals(df)
        buys = out[out["signal"] == "BUY"]
        if not buys.empty:
            assert (buys["signal_strength"] >= MIN_CONFLUENCE).all()

    def test_sell_strength_at_least_min_confluence(self, df):
        out = generate_signals(df)
        sells = out[out["signal"] == "SELL"]
        if not sells.empty:
            assert (sells["signal_strength"] >= MIN_CONFLUENCE).all()

    def test_row_count_unchanged(self, df):
        out = generate_signals(df)
        assert len(out) == len(df)

    def test_constants_exported(self):
        assert RSI_BUY_THRESHOLD < RSI_SELL_THRESHOLD
        assert BB_BUY_PCT < BB_SELL_PCT
        assert MIN_CONFLUENCE >= 1
