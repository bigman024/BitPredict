"""Unit tests for src/backtest/engine.py."""

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import run_backtest
from src.signals.generator import generate_signals


def _make_df(n: int = 300, seed: int = 99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 60_000 + rng.normal(0, 3_000, n).cumsum()
    close = close.clip(min=1_000)
    high = close + abs(rng.normal(0, 500, n))
    low = close - abs(rng.normal(0, 500, n))
    open_ = close + rng.normal(0, 200, n)
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)
    return generate_signals(df)


@pytest.fixture
def signals_df():
    return _make_df()


class TestRunBacktest:
    def test_returns_expected_keys(self, signals_df):
        result = run_backtest(signals_df)
        assert "trades" in result
        assert "equity_curve" in result
        assert "metrics" in result

    def test_metrics_keys_present(self, signals_df):
        m = run_backtest(signals_df)["metrics"]
        for key in ["total_return_pct", "buy_hold_return_pct", "alpha", "n_trades",
                    "win_rate", "sharpe_ratio", "max_drawdown_pct"]:
            assert key in m, f"Missing metric: {key}"

    def test_equity_curve_length_matches_df(self, signals_df):
        result = run_backtest(signals_df)
        assert len(result["equity_curve"]) == len(signals_df)

    def test_equity_curve_starts_near_capital(self, signals_df):
        result = run_backtest(signals_df, initial_capital=10_000)
        assert abs(result["equity_curve"].iloc[0] - 10_000) < 1_000

    def test_max_drawdown_is_non_positive(self, signals_df):
        m = run_backtest(signals_df)["metrics"]
        assert m["max_drawdown_pct"] <= 0

    def test_win_rate_in_bounds(self, signals_df):
        m = run_backtest(signals_df)["metrics"]
        assert 0 <= m["win_rate"] <= 100

    def test_no_trades_if_only_hold(self):
        df = _make_df()
        df["signal"] = "HOLD"
        result = run_backtest(df)
        assert result["metrics"]["n_trades"] == 0

    def test_requires_signal_column(self):
        df = _make_df().drop(columns=["signal"])
        with pytest.raises(ValueError, match="signal"):
            run_backtest(df)

    def test_capital_preserved_with_no_signals(self):
        df = _make_df()
        df["signal"] = "HOLD"
        result = run_backtest(df, initial_capital=5_000)
        assert result["metrics"]["final_capital"] == pytest.approx(5_000, rel=0.01)

    def test_buy_hold_return_matches_price_change(self, signals_df):
        m = run_backtest(signals_df)["metrics"]
        expected = (signals_df["close"].iloc[-1] / signals_df["close"].iloc[0] - 1) * 100
        assert m["buy_hold_return_pct"] == pytest.approx(expected, rel=0.01)
