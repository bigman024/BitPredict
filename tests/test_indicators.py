"""Unit tests for src/signals/indicators.py."""

import numpy as np
import pandas as pd
import pytest

from src.signals.indicators import add_indicators


def _make_ohlcv(n: int = 100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 50_000 + rng.normal(0, 2_000, n).cumsum()
    high = close + abs(rng.normal(0, 500, n))
    low = close - abs(rng.normal(0, 500, n))
    open_ = close + rng.normal(0, 300, n)
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)


@pytest.fixture
def ohlcv():
    return _make_ohlcv(300)


class TestAddIndicators:
    def test_returns_copy(self, ohlcv):
        out = add_indicators(ohlcv)
        assert out is not ohlcv

    def test_original_columns_preserved(self, ohlcv):
        out = add_indicators(ohlcv)
        for col in ["open", "high", "low", "close", "volume"]:
            assert col in out.columns

    def test_all_indicator_columns_present(self, ohlcv):
        out = add_indicators(ohlcv)
        for col in ["rsi", "macd", "macd_signal", "macd_hist", "bb_upper", "bb_mid", "bb_lower", "bb_pct", "atr"]:
            assert col in out.columns, f"Missing column: {col}"

    def test_rsi_in_bounds(self, ohlcv):
        out = add_indicators(ohlcv)
        rsi = out["rsi"].dropna()
        assert (rsi >= 0).all() and (rsi <= 100).all()

    def test_bb_ordering(self, ohlcv):
        out = add_indicators(ohlcv).dropna()
        assert (out["bb_upper"] >= out["bb_mid"]).all()
        assert (out["bb_mid"] >= out["bb_lower"]).all()

    def test_macd_hist_equals_macd_minus_signal(self, ohlcv):
        out = add_indicators(ohlcv).dropna()
        diff = (out["macd"] - out["macd_signal"] - out["macd_hist"]).abs()
        assert (diff < 1e-6).all()

    def test_atr_positive(self, ohlcv):
        out = add_indicators(ohlcv)
        assert (out["atr"].dropna() > 0).all()

    def test_short_series_does_not_crash(self):
        df = _make_ohlcv(10)
        out = add_indicators(df)
        assert "rsi" in out.columns

    def test_row_count_unchanged(self, ohlcv):
        out = add_indicators(ohlcv)
        assert len(out) == len(ohlcv)
