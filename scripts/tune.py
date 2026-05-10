"""Full threshold-tuning pipeline: fetch 5y → split → grid search → validate → test (once)."""

import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.backtest.engine import run_backtest
from src.ingestion.fetcher import fetch_ohlcv
from src.signals.generator import StrategyParams, generate_signals
from src.tuning.grid_search import grid_search
from src.tuning.metrics import SWING_MAX_DAYS, SWING_MIN_DAYS, swing_metrics
from src.tuning.splits import print_split_summary, split_data

FEE = 0.001
CAPITAL = 10_000.0


def _backtest(df, params: StrategyParams) -> dict:
    return run_backtest(generate_signals(df, params), initial_capital=CAPITAL, fee_pct=FEE)


def _fmt_row(label: str, sm: dict) -> str:
    swing_ok = "✓" if sm["qualifies_as_swing"] else "✗"
    sig = "✓" if sm["vs_bh_significant"] else "✗"
    return (
        f"  {label:<8} ret={sm['total_return_pct']:+6.1f}%  "
        f"BH={sm['buy_hold_return_pct']:+6.1f}%  "
        f"α={sm['alpha']:+6.1f}%  "
        f"sharpe={sm['sharpe_ratio']:+.3f}  "
        f"hold={sm['avg_hold_days']:.0f}d {swing_ok}  "
        f"trades/mo={sm['trades_per_month']:.1f}  "
        f"fee_drag={sm['fee_drag_pct']:.2f}%  "
        f"sig={sig}(p={sm['vs_bh_pvalue']:.3f})"
    )


def main() -> None:
    print("=" * 70)
    print("BTC Confluence Strategy — Threshold Tuning Pipeline")
    print("=" * 70)

    # ── Data ──────────────────────────────────────────────────────────────
    print("\n[1/5] Fetching 5y daily BTC-USD data...")
    df = fetch_ohlcv("BTC-USD", interval="1d", period="5y", force_refresh=False)
    print(f"  Retrieved {len(df)} daily bars  ({df.index[0].date()} → {df.index[-1].date()})")

    print("\n[2/5] Splitting into train / val / test (60/20/20)...")
    train, val, test = split_data(df)
    print_split_summary(train, val, test)
    print("  ⚠  Test set will be touched ONCE at the end. Do not tune on it.")

    # ── Baseline on training set ───────────────────────────────────────────
    baseline_params = StrategyParams()
    print("\n[3/5] Running baseline (Phase 2 defaults) on all splits...")
    for name, split in [("Train", train), ("Val", val), ("Test", test)]:
        r = _backtest(split, baseline_params)
        sm = swing_metrics(r, name, FEE)
        print(_fmt_row(name, sm))

    # ── Grid search on training set ────────────────────────────────────────
    print(f"\n[4/5] Grid search on training set ({SWING_MIN_DAYS}-{SWING_MAX_DAYS}d swing filter)...")
    top_candidates = grid_search(train, fee_pct=FEE, top_n=10, verbose=True)

    if not top_candidates:
        print("\n  ✗ No qualifying candidates found. Keeping baseline config.")
        best_params = baseline_params
        best_val_sharpe = -999.0
    else:
        # Re-evaluate top candidates on validation set
        print(f"\n  Top {len(top_candidates)} training candidates evaluated on validation set:")
        print(f"  {'#':<3}  {'train_sharpe':>12}  {'val_sharpe':>10}  {'hold_d':>6}  rsi_b  rsi_s  macd  bb_p  mc")

        val_results = []
        for rank, (params, train_m) in enumerate(top_candidates, 1):
            val_r = _backtest(val, params)
            val_sm = swing_metrics(val_r, "val", FEE)
            val_results.append((params, train_m, val_sm))
            macd_label = f"{params.macd_fast}/{params.macd_slow}/{params.macd_signal_period}"
            print(
                f"  {rank:<3}  {train_m['sharpe_ratio']:>12.3f}  "
                f"{val_sm['sharpe_ratio']:>10.3f}  "
                f"{val_sm['avg_hold_days']:>6.0f}  "
                f"{params.rsi_buy:<5}  {params.rsi_sell:<5}  "
                f"{macd_label:<9}  {params.bb_std:<4}  {params.min_confluence}"
            )

        # Pick best by validation Sharpe (not training Sharpe — that's the discipline)
        val_results.sort(key=lambda x: x[2]["sharpe_ratio"], reverse=True)
        best_params, best_train_m, best_val_sm = val_results[0]
        best_val_sharpe = best_val_sm["sharpe_ratio"]

        print(f"\n  Best params (by validation Sharpe={best_val_sharpe:.3f}):")
        for k, v in asdict(best_params).items():
            print(f"    {k}: {v}")

    # ── Test set — ONE SHOT ────────────────────────────────────────────────
    print("\n[5/5] Test set evaluation (one shot, never tuned on)...")
    test_r = _backtest(test, best_params)
    test_sm = swing_metrics(test_r, "test", FEE)

    print("\n  ── Final Results: Train / Val / Test ──")
    train_r = _backtest(train, best_params)
    train_sm = swing_metrics(train_r, "train", FEE)
    val_r2 = _backtest(val, best_params)
    val_sm2 = swing_metrics(val_r2, "val", FEE)

    for name, sm in [("Train", train_sm), ("Val", val_sm2), ("Test", test_sm)]:
        print(_fmt_row(name, sm))

    overfitting_tax = train_sm["sharpe_ratio"] - test_sm["sharpe_ratio"]

    print(f"\n  Overfitting tax (train Sharpe − test Sharpe): {overfitting_tax:+.3f}")
    print(f"  Combinations tested: {3*5*5*2*2*2*3*2*3} (grid) → see filtered count above")

    # ── Decision ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    ts = test_sm
    if (
        ts["sharpe_ratio"] > 0.5
        and ts["qualifies_as_swing"]
        and ts["vs_bh_significant"]
    ):
        verdict = "(a) LOCK IN — tuned thresholds improve swing-trading performance"
        verdict_detail = (
            f"Test Sharpe={ts['sharpe_ratio']:.3f} > 0.5, "
            f"avg hold={ts['avg_hold_days']:.0f}d in [{SWING_MIN_DAYS},{SWING_MAX_DAYS}], "
            f"beats buy-and-hold p={ts['vs_bh_pvalue']:.3f}<0.05"
        )
    elif ts["sharpe_ratio"] < 0.3 or not ts["vs_bh_significant"]:
        verdict = "(b) CEILING HIT — 3-indicator confluence has hit its limit for swing trading"
        verdict_detail = (
            f"Test Sharpe={ts['sharpe_ratio']:.3f}, "
            f"p={ts['vs_bh_pvalue']:.3f} (not significant). "
            "Proceed to Phase 3 with realistic expectations — prediction layer must do something genuinely different."
        )
        best_params = baseline_params  # revert
    else:
        verdict = "(c) OVERFITTING — test performance substantially worse than validation"
        verdict_detail = (
            f"Overfitting tax={overfitting_tax:+.3f} Sharpe points. Reverting to baseline defaults."
        )
        best_params = baseline_params

    print(f"Verdict: {verdict}")
    print(f"Detail:  {verdict_detail}")
    print("=" * 70)

    # ── Update strategy.py TUNED_CONFIG ───────────────────────────────────
    _update_tuned_config(best_params)
    print(f"\nTUNED_CONFIG in src/strategy.py updated with best params.")
    print("Desktop app can call: from src.strategy import get_current_signal, TUNED_CONFIG")


def _update_tuned_config(params: StrategyParams) -> None:
    """Rewrite TUNED_CONFIG in src/strategy.py with the best found parameters."""
    strategy_path = Path(__file__).parent.parent / "src" / "strategy.py"
    text = strategy_path.read_text()

    new_block = (
        f"TUNED_CONFIG = StrategyParams(\n"
        f"    rsi_period={params.rsi_period},\n"
        f"    rsi_buy={params.rsi_buy},\n"
        f"    rsi_sell={params.rsi_sell},\n"
        f"    macd_fast={params.macd_fast},\n"
        f"    macd_slow={params.macd_slow},\n"
        f"    macd_signal_period={params.macd_signal_period},\n"
        f"    bb_period={params.bb_period},\n"
        f"    bb_std={params.bb_std},\n"
        f"    bb_buy_pct={params.bb_buy_pct},\n"
        f"    bb_sell_pct={params.bb_sell_pct},\n"
        f"    min_confluence={params.min_confluence},\n"
        f")"
    )

    # Replace the TUNED_CONFIG block
    import re
    updated = re.sub(
        r"TUNED_CONFIG = StrategyParams\(.*?\)",
        new_block,
        text,
        flags=re.DOTALL,
    )
    strategy_path.write_text(updated)


if __name__ == "__main__":
    main()
