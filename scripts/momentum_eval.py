"""Momentum strategy evaluation: 18-combination grid → train/val/test verdict."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import itertools

import numpy as np
import pandas as pd

from src.backtest.engine import run_backtest
from src.ingestion.fetcher import fetch_ohlcv
from src.signals.momentum_strategy import MomentumParams, generate_momentum_signals
from src.tuning.metrics import swing_metrics
from src.tuning.splits import print_split_summary, split_data

FEE = 0.001
CAPITAL = 10_000.0
STOP_LOSS = 0.05
PROFIT_TARGET = 0.08
MAX_HOLD = 21
N_COMBOS = 0  # filled at runtime

_VOL_THRESHOLDS = [1.0, 1.2, 1.5]
_MOM_CUTOFFS = [0.60, 0.70, 0.80]
_MACD_VARIANTS = [(12, 26, 9), (8, 21, 5)]

# Bonferroni multiplier = total combinations tested
_N_COMPARISONS = len(_VOL_THRESHOLDS) * len(_MOM_CUTOFFS) * len(_MACD_VARIANTS)


def _run_combo(raw_df: pd.DataFrame, params: MomentumParams, split_name: str) -> dict:
    sig_df = generate_momentum_signals(raw_df, params)
    result = run_backtest(
        sig_df,
        initial_capital=CAPITAL,
        fee_pct=FEE,
        stop_loss_pct=STOP_LOSS,
        profit_target_pct=PROFIT_TARGET,
        max_hold_days=MAX_HOLD,
    )
    sm = swing_metrics(result, split_name, FEE)
    # hit rate: profitable BUY entries / all BUY entries (entries = trades)
    trades = result["trades"]
    n_buy = len(trades)
    n_profitable = sum(1 for t in trades if t["pnl_pct"] > 0)
    sm["hit_rate"] = round(n_profitable / n_buy * 100, 1) if n_buy else 0.0
    return sm


def _print_row(label: str, sm: dict, p_raw: float | None = None):
    p_bonf = min(p_raw * _N_COMPARISONS, 1.0) if p_raw is not None else float("nan")
    sig = "✓" if p_bonf < 0.05 else "✗"
    swing_ok = "✓" if sm["qualifies_as_swing"] else "✗"
    print(
        f"  {label:<8}  ret={sm['total_return_pct']:+6.1f}%  BH={sm['buy_hold_return_pct']:+6.1f}%"
        f"  α={sm['alpha']:+6.1f}%  sharpe={sm['sharpe_ratio']:+.3f}"
        f"  hold={sm['avg_hold_days']:.0f}d{swing_ok}"
        f"  trades/mo={sm['trades_per_month']:.1f}"
        f"  fee={sm['fee_drag_pct']:.2f}%  hit={sm['hit_rate']:.0f}%"
        f"  p={p_bonf:.3f}(bonf){sig}"
    )


def main():
    print("=" * 70)
    print("Momentum Strategy Evaluation — Rally Detector")
    print(f"Grid: {_N_COMPARISONS} combinations | Stop {STOP_LOSS:.0%} | Target {PROFIT_TARGET:.0%} | MaxHold {MAX_HOLD}d")
    print("=" * 70)

    # ── Data ──────────────────────────────────────────────────────────────
    print("\n[1/4] Loading data...")
    raw = fetch_ohlcv("BTC-USD", interval="1d", period="max", source="binance")
    train_raw, val_raw, test_raw = split_data(raw)
    print_split_summary(train_raw, val_raw, test_raw)

    # ── Grid search on training set ───────────────────────────────────────
    print(f"\n[2/4] Running {_N_COMPARISONS} combinations on training set...")
    combos = list(itertools.product(_VOL_THRESHOLDS, _MOM_CUTOFFS, _MACD_VARIANTS))
    train_results = []

    for i, (vol, mom, macd) in enumerate(combos):
        params = MomentumParams(
            vol_threshold=vol,
            mom_pct_cutoff=mom,
            macd_fast=macd[0],
            macd_slow=macd[1],
            macd_signal_period=macd[2],
        )
        sm = _run_combo(train_raw, params, "train")
        train_results.append((params, sm))
        print(f"  [{i+1:>2}/{_N_COMPARISONS}]  vol={vol}  mom_p{int(mom*100)}  macd={macd[0]}/{macd[1]}/{macd[2]}"
              f"  train_sharpe={sm['sharpe_ratio']:+.3f}", end="\r")

    print()
    train_results.sort(key=lambda x: x[1]["sharpe_ratio"], reverse=True)
    print(f"\n  Top 3 by train Sharpe:")
    for params, sm in train_results[:3]:
        print(f"    vol={params.vol_threshold}  mom_p{int(params.mom_pct_cutoff*100)}"
              f"  macd={params.macd_fast}/{params.macd_slow}/{params.macd_signal_period}"
              f"  → sharpe={sm['sharpe_ratio']:+.3f}  trades={sm['n_trades']}")

    # ── Select best by validation set ────────────────────────────────────
    print("\n[3/4] Selecting best params by validation Sharpe...")
    val_results = []
    for params, _ in train_results:
        sm_val = _run_combo(val_raw, params, "val")
        val_results.append((params, sm_val))

    val_results.sort(key=lambda x: x[1]["sharpe_ratio"], reverse=True)
    best_params, best_val_sm = val_results[0]
    train_sm_for_best = next(sm for p, sm in train_results
                             if (p.vol_threshold, p.mom_pct_cutoff, p.macd_fast)
                             == (best_params.vol_threshold, best_params.mom_pct_cutoff, best_params.macd_fast))

    print(f"\n  Best params (by val Sharpe):")
    print(f"    vol_threshold={best_params.vol_threshold}")
    print(f"    mom_pct_cutoff={best_params.mom_pct_cutoff}  (top {(1-best_params.mom_pct_cutoff):.0%})")
    print(f"    macd={best_params.macd_fast}/{best_params.macd_slow}/{best_params.macd_signal_period}")

    # ── Touch test set ONCE ───────────────────────────────────────────────
    print("\n[4/4] Test set evaluation (touched once)...")
    test_sm = _run_combo(test_raw, best_params, "test")
    p_raw = test_sm["vs_bh_pvalue"]

    print("\n" + "─" * 70)
    print(f"{'Split':<8}  {'ret':>7}  {'BH':>7}  {'α':>7}  {'sharpe':>8}  "
          f"{'hold':>6}  {'tr/mo':>6}  {'fee':>6}  {'hit':>5}  {'p(bonf)':>9}")
    print("─" * 70)

    _print_row("train", train_sm_for_best)
    _print_row("val", best_val_sm)
    _print_row("test", test_sm, p_raw=p_raw)

    print("─" * 70)

    # Sharpe progression
    sharpe_gap = train_sm_for_best["sharpe_ratio"] - test_sm["sharpe_ratio"]
    print(f"\n  Sharpe progression: train={train_sm_for_best['sharpe_ratio']:+.3f}"
          f"  val={best_val_sm['sharpe_ratio']:+.3f}"
          f"  test={test_sm['sharpe_ratio']:+.3f}"
          f"  (overfit gap train→test: {sharpe_gap:+.3f})")

    # ── Verdict ───────────────────────────────────────────────────────────
    p_bonf = min(p_raw * _N_COMPARISONS, 1.0)
    test_sharpe = test_sm["sharpe_ratio"]
    qualifies = test_sm["qualifies_as_swing"]
    beats_bh_sig = p_bonf < 0.05

    real_edge = test_sharpe > 0.5 and beats_bh_sig and qualifies
    marginal = test_sharpe > 0.0 and test_sm["alpha"] > 0

    print("\n" + "=" * 70)
    if real_edge:
        verdict = "(a) REAL EDGE"
        detail = (f"Test Sharpe={test_sharpe:.3f}>0.5, Bonferroni p={p_bonf:.3f}<0.05, "
                  f"swing-qualified={qualifies}")
        recommendation = "Integrate momentum layer into BitPredict app as secondary signal."
    elif marginal:
        verdict = "(b) MARGINAL — better than baseline, not significant"
        detail = (f"Test Sharpe={test_sharpe:.3f}, α={test_sm['alpha']:+.1f}%, "
                  f"Bonferroni p={p_bonf:.3f} — does not clear the bar after correction.")
        recommendation = "Can be shown in app 'experimental signals' view. Do not rely on it."
    else:
        verdict = "(c) NO EDGE"
        detail = (f"Test Sharpe={test_sharpe:.3f}, α={test_sm['alpha']:+.1f}%, "
                  f"Bonferroni p={p_bonf:.3f}. Rally detector does not beat buy-and-hold.")
        recommendation = "Question answered. Use the analog-matching app as built. Do not integrate."

    print(f"Verdict: {verdict}")
    print(f"Detail:  {detail}")
    print(f"Action:  {recommendation}")
    print("=" * 70)


if __name__ == "__main__":
    main()
