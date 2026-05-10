"""Phase 5.5 calibration: inverted UNFAVORABLE → BUY signal.

Runs walk-forward on all 3 splits. Reports accuracy tables, confidence-binned
results, regime-conditional breakdown, regime-filter backtest comparison, and
calibrated target/stop constants. Prints verdict (a/b/c) at end.

Only UNFAVORABLE→BUY is tested. FAVORABLE stays disabled.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src.analogs.matcher import find_analogs
from src.backtest.engine import run_backtest
from src.features.engineering import FEATURE_COLS, build_features
from src.features.regime import add_regime
from src.ingestion.fetcher import fetch_ohlcv
from src.tuning.metrics import swing_metrics
from src.tuning.splits import split_data

HORIZONS = [7, 14, 21]
N_ANALOGS = 20
MIN_ANALOGS = 10
MIN_TIME_GAP = 180
UNFAV_THRESHOLD = 0.40
FEE = 0.001
CAPITAL = 10_000.0
SUPPRESS_REGIMES = {"trend_down"}


def _is_buy_signal(analogs: pd.DataFrame, horizon: int = 14) -> tuple[bool, float]:
    col = f"outcome_{horizon}d"
    if analogs.empty or col not in analogs.columns:
        return False, 0.5
    outcomes = analogs[col].dropna()
    if len(outcomes) < MIN_ANALOGS:
        return False, 0.5
    wr = float((outcomes > 0).mean())
    return wr <= UNFAV_THRESHOLD, wr


def _pval(n_up: int, n: int) -> float:
    if n == 0:
        return float("nan")
    return binomtest(n_up, n, p=0.5, alternative="two-sided").pvalue


def _run_split(
    df_feat: pd.DataFrame,
    raw: pd.DataFrame,
    split_raw: pd.DataFrame,
    cols: list[str],
    name: str,
) -> pd.DataFrame:
    split_set = set(split_raw.index)
    eval_idx = [
        i for i, dt in enumerate(df_feat.index)
        if dt in split_set and i + max(HORIZONS) < len(df_feat)
    ]
    rows = []
    for pos, i in enumerate(eval_idx):
        if pos % 40 == 0:
            print(f"  [{name}] {pos+1}/{len(eval_idx)}...", end="\r")
        try:
            sub = df_feat.iloc[: i + 1]
            analogs = find_analogs(
                sub, cols, n_analogs=N_ANALOGS,
                outcome_horizons=HORIZONS,
                min_analogs=MIN_ANALOGS,
                min_time_gap_days=MIN_TIME_GAP,
            )
            is_buy, wr = _is_buy_signal(analogs, 14)
            if not is_buy:
                continue

            entry_price = float(raw["close"].iloc[i])
            regime = str(df_feat.iloc[i].get("regime", "choppy"))

            row = {
                "split": name,
                "date": df_feat.index[i],
                "regime": regime,
                "analog_win_rate": round(wr, 4),
                "confidence": round(1.0 - wr, 4),
            }
            for h in HORIZONS:
                fp = float(raw["close"].iloc[i + h])
                ret = (fp - entry_price) / entry_price
                row[f"actual_up_{h}d"] = 1 if ret > 0 else 0
                row[f"actual_ret_{h}d"] = round(ret, 4)

            # For target/stop estimation from the analogs themselves
            if "outcome_14d" in analogs.columns:
                oc = analogs["outcome_14d"].dropna()
                row["analog_median_ret"] = float(oc.median()) if not oc.empty else float("nan")
                row["analog_p25_ret"] = float(oc.quantile(0.25)) if not oc.empty else float("nan")
                pos_oc = oc[oc > 0]
                row["analog_median_pos_ret"] = float(pos_oc.median()) if not pos_oc.empty else float("nan")

            rows.append(row)
        except Exception:
            continue

    print(f"  [{name}] done — {len(rows)} BUY signals evaluated.       ")
    return pd.DataFrame(rows)


def _accuracy_row(sub: pd.DataFrame, label: str, horizon: int) -> None:
    col_u = f"actual_up_{horizon}d"
    col_r = f"actual_ret_{horizon}d"
    n = len(sub)
    if n == 0:
        print(f"  {label:<30} n=0 — no signals")
        return
    n_up = int(sub[col_u].sum())
    wr = n_up / n
    med = sub[col_r].median()
    p = _pval(n_up, n)
    sig = " *" if p < 0.05 else ("  ?" if p < 0.20 else "")
    print(f"  {label:<30} n={n:>3}  n_up={n_up:>3}  win={wr:>5.1%}  "
          f"med={med:>+6.1%}  p={p:.4f}{sig}")


def _build_signal_df(
    buy_df: pd.DataFrame, split_raw: pd.DataFrame, suppress: bool
) -> pd.DataFrame:
    sig_df = split_raw.copy()
    sig_df["signal"] = "HOLD"
    sig_df["signal_strength"] = 0
    sig_df["rationale"] = "analog_buy"
    for _, r in buy_df.iterrows():
        dt = r["date"]
        if dt not in sig_df.index:
            continue
        if suppress and r["regime"] in SUPPRESS_REGIMES:
            continue
        sig_df.loc[dt, "signal"] = "BUY"
        sig_df.loc[dt, "signal_strength"] = 1
    return sig_df


def main():
    print("=" * 70)
    print("Phase 5.5 Calibration — Inverted UNFAVORABLE → BUY Signal")
    print("=" * 70)

    print("\nLoading data...")
    raw = fetch_ohlcv("BTC-USD", interval="1d", period="max", source="binance")
    df_feat = add_regime(build_features(raw))
    cols = [c for c in FEATURE_COLS if c in df_feat.columns]
    train_raw, val_raw, test_raw = split_data(raw)

    splits = [("train", train_raw), ("val", val_raw), ("test", test_raw)]
    for name, s in splits:
        r = s["close"].iloc[-1] / s["close"].iloc[0] - 1
        print(f"  {name}: {s.index[0].date()} → {s.index[-1].date()}  BTC={r:+.0%}")

    # ── Walk-forward ─────────────────────────────────────────────────────────
    print("\nRunning walk-forward BUY signal detection across all splits...")
    all_dfs = {}
    for name, split_raw in splits:
        all_dfs[name] = _run_split(df_feat, raw, split_raw, cols, name)

    all_df = pd.concat(all_dfs.values(), ignore_index=True) if all_dfs else pd.DataFrame()

    # ── Table A: Per-split accuracy at 14d ───────────────────────────────────
    print("\n" + "─" * 70)
    print("Table A: Per-split BUY accuracy at 7d / 14d / 21d horizons")
    print("─" * 70)
    for name in ["train", "val", "test"]:
        sub = all_dfs.get(name, pd.DataFrame())
        for h in HORIZONS:
            _accuracy_row(sub, f"{name} {h}d", h)

    # ── Table B: Confidence-binned accuracy ──────────────────────────────────
    print("\n" + "─" * 70)
    print("Table B: Confidence-binned BUY accuracy (all splits, 14d horizon)")
    print("─" * 70)
    if not all_df.empty:
        high = all_df[all_df["confidence"] >= 0.65]
        med  = all_df[(all_df["confidence"] >= 0.60) & (all_df["confidence"] < 0.65)]
        _accuracy_row(high, "High conf (wr≤0.35, ≥0.65)", 14)
        _accuracy_row(med,  "Med  conf (wr 0.35-0.40)",   14)
        _accuracy_row(all_df, "All BUY signals",           14)

    # ── Table C: Regime breakdown ─────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("Table C: BUY accuracy by regime (all splits, 14d horizon)")
    print("─" * 70)
    if not all_df.empty:
        for regime in ["trend_up", "trend_down", "high_vol", "choppy"]:
            sub = all_df[all_df["regime"] == regime]
            suppressed = "SUPPRESSED" if regime in SUPPRESS_REGIMES else ""
            _accuracy_row(sub, f"{regime:<14} {suppressed}", 14)

    # ── Table D: Backtest with vs without trend_down suppression ─────────────
    print("\n" + "─" * 70)
    print("Table D: Backtest comparison — no filter vs trend_down suppression")
    print("─" * 70)
    print(f"  {'Split':<7} {'Filter':<18} {'Return':>8}  {'B&H':>8}  "
          f"{'Alpha':>7}  {'Sharpe':>7}  {'Trades':>7}")
    print("  " + "─" * 62)
    for name, split_raw in splits:
        buy_df = all_dfs.get(name, pd.DataFrame())
        for suppress, label in [(False, "no filter"), (True, "suppress trend_down")]:
            sig_df = _build_signal_df(buy_df, split_raw, suppress)
            result = run_backtest(sig_df, initial_capital=CAPITAL, fee_pct=FEE)
            sm = swing_metrics(result, f"{name}_{label}", FEE)
            print(f"  {name:<7} {label:<18} "
                  f"{sm['total_return_pct']:>+7.1f}%  "
                  f"{sm['buy_hold_return_pct']:>+7.1f}%  "
                  f"{sm['alpha']:>+6.1f}%  "
                  f"{sm['sharpe_ratio']:>+6.3f}  "
                  f"{sm['n_trades']:>7}")

    # ── Calibrated target/stop constants ─────────────────────────────────────
    print("\n" + "─" * 70)
    print("Calibrated target/stop from analog distributions (for recommender)")
    print("─" * 70)
    if not all_df.empty and "analog_median_pos_ret" in all_df.columns:
        # Use non-suppressed BUY signals (as they'll be the ones that fire)
        active = all_df[~all_df["regime"].isin(SUPPRESS_REGIMES)]
        target_pct = float(active["analog_median_pos_ret"].median()) if not active.empty else 0.07
        stop_pct   = float(active["analog_p25_ret"].median())        if not active.empty else -0.05
        # Also cross-check against actual realized returns
        actual_pos = active[active["actual_up_14d"] == 1]["actual_ret_14d"]
        actual_neg = active[active["actual_up_14d"] == 0]["actual_ret_14d"]
        print(f"  Analog-implied target (median of pos analog outcomes): {target_pct:+.1%}")
        print(f"  Analog-implied stop   (25th pct of all analog outcomes): {stop_pct:+.1%}")
        if not actual_pos.empty:
            print(f"  Actual realized gain  (median of winning BUY trades): {actual_pos.median():+.1%}")
        if not actual_neg.empty:
            print(f"  Actual realized loss  (median of losing  BUY trades): {actual_neg.median():+.1%}")
        print(f"\n  → Bake into recommender:")
        print(f"    CALIBRATED_TARGET_PCT = {target_pct:.3f}")
        print(f"    CALIBRATED_STOP_PCT   = {stop_pct:.3f}")
    else:
        target_pct = 0.07
        stop_pct   = -0.05
        print("  (insufficient data — using defaults: target=7%, stop=-5%)")

    # ── Verdict ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)

    all_pass_60 = True
    any_significant = False
    for name in ["train", "val", "test"]:
        sub = all_dfs.get(name, pd.DataFrame())
        if sub.empty:
            all_pass_60 = False
            continue
        col_u = "actual_up_14d"
        n = len(sub)
        n_up = int(sub[col_u].sum())
        wr = n_up / n if n > 0 else 0
        p = _pval(n_up, n)
        if wr < 0.60:
            all_pass_60 = False
        if p < 0.05:
            any_significant = True

    train_sub = all_dfs.get("train", pd.DataFrame())
    val_sub   = all_dfs.get("val",   pd.DataFrame())
    train_wr  = train_sub["actual_up_14d"].mean() if not train_sub.empty else 0
    val_wr    = val_sub["actual_up_14d"].mean()   if not val_sub.empty   else 0
    test_sub  = all_dfs.get("test", pd.DataFrame())
    test_wr   = test_sub["actual_up_14d"].mean()  if not test_sub.empty  else 0
    test_p    = _pval(
        int(test_sub["actual_up_14d"].sum()) if not test_sub.empty else 0,
        len(test_sub)
    )

    if all_pass_60 and any_significant:
        print("Verdict (a): BUY signal calibrates well across all 3 splits.")
        print("  → Proceed to app integration.")
        print("  → Suppress trend_down regime.")
        print(f"  → Bake in: target={target_pct:.1%}, stop={stop_pct:.1%}")
        verdict = "a"

    elif (train_wr >= 0.60 and val_wr >= 0.60):
        print("Verdict (b): BUY signal good on train/val but weaker on test.")
        print(f"  test win rate: {test_wr:.1%} (p={test_p:.4f})")
        print("  → Integrate with tighter confidence threshold (≥0.65 only).")
        print("  → Reduced position sizing, stricter disclaimer.")
        verdict = "b"

    else:
        print("Verdict (c): BUY signal does not hold across all splits.")
        print("  → No app integration. NEUTRAL-only mode continues.")
        verdict = "c"

    print("=" * 70)
    return verdict


if __name__ == "__main__":
    main()
