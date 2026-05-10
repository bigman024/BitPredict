"""Tests for tuning modules: splits, metrics, grid_search (smoke tests)."""

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import run_backtest
from src.signals.generator import StrategyParams, generate_signals
from src.tuning.metrics import SWING_MAX_DAYS, SWING_MIN_DAYS, swing_metrics
from src.tuning.splits import split_data


def _make_ohlcv(n: int = 500, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 60_000 + rng.normal(0, 3_000, n).cumsum()
    close = close.clip(min=1_000)
    high = close + abs(rng.normal(0, 500, n))
    low = close - abs(rng.normal(0, 500, n))
    open_ = close + rng.normal(0, 200, n)
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    idx = pd.date_range("2021-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


@pytest.fixture
def ohlcv():
    return _make_ohlcv()


class TestSplitData:
    def test_three_splits_returned(self, ohlcv):
        train, val, test = split_data(ohlcv)
        assert len(train) + len(val) + len(test) == len(ohlcv)

    def test_no_overlap(self, ohlcv):
        train, val, test = split_data(ohlcv)
        assert train.index[-1] < val.index[0]
        assert val.index[-1] < test.index[0]

    def test_chronological_order(self, ohlcv):
        train, val, test = split_data(ohlcv)
        assert train.index[0] == ohlcv.index[0]
        assert test.index[-1] == ohlcv.index[-1]

    def test_approximate_fractions(self, ohlcv):
        train, val, test = split_data(ohlcv, train_frac=0.6, val_frac=0.2)
        n = len(ohlcv)
        assert abs(len(train) / n - 0.6) < 0.05
        assert abs(len(val) / n - 0.2) < 0.05

    def test_custom_fractions(self, ohlcv):
        train, val, test = split_data(ohlcv, train_frac=0.7, val_frac=0.15)
        assert len(train) + len(val) + len(test) == len(ohlcv)


class TestSwingMetrics:
    def _run(self, df, params=None):
        sdf = generate_signals(df, params)
        return run_backtest(sdf)

    def test_returns_expected_keys(self, ohlcv):
        result = self._run(ohlcv)
        sm = swing_metrics(result)
        for key in [
            "total_return_pct", "sharpe_ratio", "avg_hold_days",
            "trades_per_month", "fee_drag_pct", "in_window_hit_rate",
            "qualifies_as_swing", "vs_bh_pvalue", "vs_bh_significant",
        ]:
            assert key in sm, f"Missing key: {key}"

    def test_qualifies_flag_correct(self, ohlcv):
        result = self._run(ohlcv)
        sm = swing_metrics(result)
        expected = SWING_MIN_DAYS <= sm["avg_hold_days"] <= SWING_MAX_DAYS
        assert sm["qualifies_as_swing"] == expected

    def test_no_trades_zero_hit_rate(self, ohlcv):
        sdf = generate_signals(ohlcv)
        sdf["signal"] = "HOLD"
        result = run_backtest(sdf)
        sm = swing_metrics(result)
        assert sm["in_window_hit_rate"] == 0.0
        assert sm["n_trades"] == 0

    def test_pvalue_in_range(self, ohlcv):
        result = self._run(ohlcv)
        sm = swing_metrics(result)
        assert 0.0 <= sm["vs_bh_pvalue"] <= 1.0

    def test_fee_drag_positive(self, ohlcv):
        result = self._run(ohlcv)
        sm = swing_metrics(result, fee_pct=0.001)
        assert sm["fee_drag_pct"] >= 0.0


class TestStrategyParams:
    def test_defaults_match_baseline(self):
        p = StrategyParams()
        assert p.rsi_buy == 35
        assert p.rsi_sell == 65
        assert p.min_confluence == 2

    def test_custom_params_passed_through(self, ohlcv):
        p = StrategyParams(rsi_buy=25, rsi_sell=75, min_confluence=1)
        out = generate_signals(ohlcv, p)
        assert "signal" in out.columns

    def test_none_params_uses_defaults(self, ohlcv):
        out_none = generate_signals(ohlcv, None)
        out_default = generate_signals(ohlcv, StrategyParams())
        assert out_none["signal"].equals(out_default["signal"])


class TestEngineHoldDays:
    def test_hold_days_in_trades(self, ohlcv):
        sdf = generate_signals(ohlcv)
        result = run_backtest(sdf)
        for trade in result["trades"]:
            assert "hold_days" in trade
            assert trade["hold_days"] >= 0

    def test_avg_hold_days_in_metrics(self, ohlcv):
        sdf = generate_signals(ohlcv)
        result = run_backtest(sdf)
        assert "avg_hold_days" in result["metrics"]

    def test_trades_per_month_in_metrics(self, ohlcv):
        sdf = generate_signals(ohlcv)
        result = run_backtest(sdf)
        assert "trades_per_month" in result["metrics"]
        assert result["metrics"]["trades_per_month"] >= 0

    def test_fee_drag_pct_in_metrics(self, ohlcv):
        sdf = generate_signals(ohlcv)
        result = run_backtest(sdf, fee_pct=0.001)
        m = result["metrics"]
        assert "fee_drag_pct" in m
        expected = m["n_trades"] * 2 * 0.1
        assert abs(m["fee_drag_pct"] - expected) < 0.01
