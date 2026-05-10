from __future__ import annotations

import itertools
from dataclasses import asdict

import pandas as pd

from src.backtest.engine import run_backtest
from src.signals.generator import StrategyParams, generate_signals

SWING_MIN_DAYS = 3
SWING_MAX_DAYS = 21

# Swing-trading parameter grid
_GRID = {
    "rsi_period": [7, 10, 14],
    "rsi_buy": [20, 25, 30, 35, 40],
    "rsi_sell": [60, 65, 70, 75, 80],
    "bb_period": [14, 20],
    "bb_std": [1.5, 2.0],
    "bb_buy_pct": [0.10, 0.20],
    "bb_sell_pct": [0.70, 0.80, 0.90],
    # (macd_fast, macd_slow, macd_signal_period)
    "_macd": [(8, 21, 5), (12, 26, 9)],
    "min_confluence": [1, 2, 3],
}


def _build_params(combo: dict) -> StrategyParams:
    macd = combo.pop("_macd")
    return StrategyParams(
        macd_fast=macd[0],
        macd_slow=macd[1],
        macd_signal_period=macd[2],
        **combo,
    )


def grid_search(
    train_df: pd.DataFrame,
    fee_pct: float = 0.001,
    top_n: int = 10,
    verbose: bool = True,
) -> list[tuple[StrategyParams, dict]]:
    """Run parametric grid search on training data only.

    Disqualifies combinations where avg_hold_days falls outside [3, 21].
    Ranks by Sharpe ratio. Returns top_n (params, metrics) tuples.
    """
    keys = list(_GRID.keys())
    values = list(_GRID.values())

    all_combos = list(itertools.product(*values))
    total = len(all_combos)

    # Pre-filter: drop combos where rsi_buy >= rsi_sell
    rsi_buy_idx = keys.index("rsi_buy")
    rsi_sell_idx = keys.index("rsi_sell")
    valid_combos = [c for c in all_combos if c[rsi_buy_idx] < c[rsi_sell_idx]]
    filtered_count = total - len(valid_combos)

    if verbose:
        print(f"  Grid: {total} total combinations")
        print(f"  Filtered {filtered_count} invalid (rsi_buy >= rsi_sell)")
        print(f"  Running {len(valid_combos)} backtests on training set...")

    results: list[tuple[StrategyParams, dict]] = []
    disqualified_hold = 0
    no_trades = 0

    for i, combo_vals in enumerate(valid_combos):
        combo = dict(zip(keys, combo_vals))
        params = _build_params(combo)

        try:
            signals_df = generate_signals(train_df, params)
            result = run_backtest(signals_df, initial_capital=10_000, fee_pct=fee_pct)
        except Exception:
            continue

        m = result["metrics"]
        if m["n_trades"] == 0:
            no_trades += 1
            continue

        avg_hold = m["avg_hold_days"]
        if not (SWING_MIN_DAYS <= avg_hold <= SWING_MAX_DAYS):
            disqualified_hold += 1
            continue

        results.append((params, m))

        if verbose and (i + 1) % 200 == 0:
            print(f"    {i + 1}/{len(valid_combos)} done  ({len(results)} qualify so far)")

    if verbose:
        print(f"  Disqualified (hold outside {SWING_MIN_DAYS}-{SWING_MAX_DAYS}d): {disqualified_hold}")
        print(f"  Disqualified (no trades): {no_trades}")
        print(f"  Qualifying candidates: {len(results)}")

    results.sort(key=lambda x: x[1]["sharpe_ratio"], reverse=True)
    return results[:top_n]
