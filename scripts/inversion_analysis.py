"""Inversion analysis: are FAVORABLE/UNFAVORABLE analog verdicts systematically inverted?

Steps:
  1. Replicate walk-forward verdicts across train/val/test, report accuracy + p-values.
  2. Backtest original vs inverted signal mapping on all three splits.
  3. Regime-conditional breakdown — does inversion vary by bull/bear/choppy?
  4. Print verdict (a), (b), or (c).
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
FAV_THRESHOLD = 0.60
UNFAV_THRESHOLD = 0.40
FEE = 0.001
CAPITAL = 10_000.0


# ── Helpers ──────────────────────────────────────────────────────────────────

def _directional_verdict(analogs: pd.DataFrame, horizon: int = 14) -> tuple[str, float]:
    """Reconstruct original FAVORABLE/UNFAVORABLE verdict from analog win rate."""
    col = f"outcome_{horizon}d"
    if analogs.empty or col not in analogs.columns:
        return "NEUTRAL", 0.5
    outcomes = analogs[col].dropna()
    if len(outcomes) < MIN_ANALOGS:
        return "NEUTRAL", 0.5
    wr = float((outcomes > 0).mean())
    if wr >= FAV_THRESHOLD:
        return "FAVORABLE", wr
    if wr <= UNFAV_THRESHOLD:
        return "UNFAVORABLE", wr
    return "NEUTRAL", wr


def _pval(n_up: int, n_total: int) -> float:
    if n_total == 0:
        return float("nan")
    return binomtest(n_up, n_total, p=0.5, alternative="two-sided").pvalue


def _run_split_walkforward(
    df_feat: pd.DataFrame,
    raw: pd.DataFrame,
    split_raw: pd.DataFrame,
    cols: list[str],
    split_name: str,
) -> pd.DataFrame:
    """Walk-forward verdict generation for one split. Returns results DataFrame."""
    split_idx_set = set(split_raw.index)
    eval_indices = [
        i for i, dt in enumerate(df_feat.index)
        if dt in split_idx_set and i + max(HORIZONS) < len(df_feat)
    ]

    rows = []
    for pos, i in enumerate(eval_indices):
        if pos % 30 == 0:
            print(f"  [{split_name}] {pos+1}/{len(eval_indices)}...", end="\r")
        try:
            sub_feat = df_feat.iloc[: i + 1]
            analogs = find_analogs(
                sub_feat, cols, n_analogs=N_ANALOGS,
                outcome_horizons=HORIZONS,
                min_analogs=MIN_ANALOGS,
                min_time_gap_days=MIN_TIME_GAP,
            )
            row = {
                "split": split_name,
                "date": df_feat.index[i],
                "regime": str(df_feat.iloc[i].get("regime", "choppy")),
            }
            for h in HORIZONS:
                verdict, wr = _directional_verdict(analogs, h)
                future_price = float(raw["close"].iloc[i + h])
                entry_price = float(raw["close"].iloc[i])
                actual_ret = (future_price - entry_price) / entry_price
                row[f"verdict_{h}d"] = verdict
                row[f"pred_wr_{h}d"] = round(wr, 3)
                row[f"actual_up_{h}d"] = 1 if actual_ret > 0 else 0
                row[f"actual_ret_{h}d"] = round(actual_ret, 4)
            rows.append(row)
        except Exception:
            continue

    print(f"  [{split_name}] done — {len(rows)} bars evaluated.       ")
    return pd.DataFrame(rows)


def _accuracy_table(df_res: pd.DataFrame, split_name: str, horizon: int):
    col_v = f"verdict_{horizon}d"
    col_u = f"actual_up_{horizon}d"
    col_r = f"actual_ret_{horizon}d"
    rows = []
    for verdict in ["FAVORABLE", "UNFAVORABLE", "NEUTRAL"]:
        sub = df_res[df_res[col_v] == verdict]
        n = len(sub)
        if n == 0:
            continue
        n_up = int(sub[col_u].sum())
        wr = n_up / n
        med = sub[col_r].median()
        p = _pval(n_up, n)
        rows.append((split_name, horizon, verdict, n, n_up, wr, med, p))
    return rows


def _build_signal_df(df_res: pd.DataFrame, raw: pd.DataFrame,
                      split_raw: pd.DataFrame, horizon: int,
                      invert: bool) -> pd.DataFrame:
    """Build signal DataFrame aligned to raw OHLCV for run_backtest."""
    col_v = f"verdict_{horizon}d"
    sig_df = split_raw.copy()
    sig_df["signal"] = "HOLD"
    sig_df["signal_strength"] = 0
    sig_df["rationale"] = "analog"

    for _, r in df_res.iterrows():
        dt = r["date"]
        if dt not in sig_df.index:
            continue
        verdict = r[col_v]
        if verdict == "NEUTRAL":
            continue
        if invert:
            signal = "SELL" if verdict == "FAVORABLE" else "BUY"
        else:
            signal = "BUY" if verdict == "FAVORABLE" else "SELL"
        sig_df.loc[dt, "signal"] = signal
        sig_df.loc[dt, "signal_strength"] = 1

    return sig_df


def _backtest_summary(sig_df: pd.DataFrame, label: str) -> dict:
    result = run_backtest(sig_df, initial_capital=CAPITAL, fee_pct=FEE)
    sm = swing_metrics(result, label, FEE)
    return sm


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("Inversion Analysis — FAVORABLE/UNFAVORABLE Analog Verdicts")
    print("=" * 70)

    print("\nLoading data...")
    raw = fetch_ohlcv("BTC-USD", interval="1d", period="max", source="binance")
    df_feat = add_regime(build_features(raw))
    cols = [c for c in FEATURE_COLS if c in df_feat.columns]
    train_raw, val_raw, test_raw = split_data(raw)

    splits = [("train", train_raw), ("val", val_raw), ("test", test_raw)]
    for name, s in splits:
        btc_ret = (s["close"].iloc[-1] / s["close"].iloc[0] - 1)
        print(f"  {name}: {s.index[0].date()} → {s.index[-1].date()}  "
              f"BTC return={btc_ret:+.0%}")

    # ── Step 1: Walk-forward accuracy ────────────────────────────────────────
    print("\n[1/4] Walk-forward verdict accuracy across all splits...")
    all_results = {}
    for split_name, split_raw in splits:
        df_res = _run_split_walkforward(df_feat, raw, split_raw, cols, split_name)
        all_results[split_name] = df_res

    all_df = pd.concat(all_results.values(), ignore_index=True)

    print("\n" + "─" * 85)
    print(f"{'Split':<7} {'Hor':>4}  {'Verdict':<12} {'n':>4}  {'n_up':>5}  "
          f"{'Actual Win%':>11}  {'Median Ret':>10}  {'p-value':>8}")
    print("─" * 85)

    table_rows = []
    for split_name, _ in splits:
        df_res = all_results[split_name]
        for h in HORIZONS:
            rows = _accuracy_table(df_res, split_name, h)
            table_rows.extend(rows)

    for split_name, h, verdict, n, n_up, wr, med, p in table_rows:
        sig = " *" if p < 0.05 else ("  ?" if p < 0.20 else "")
        print(f"{split_name:<7} {h:>4}d  {verdict:<12} {n:>4}  {n_up:>5}  "
              f"{wr:>11.1%}  {med:>+10.1%}  {p:>8.4f}{sig}")
    print("─" * 85)
    print("* p<0.05 (significant vs 50% baseline)")

    # Inversion pattern summary
    print("\n  Inversion check (FAVORABLE <50% win, UNFAVORABLE >50% win):")
    inversion_holds = {}
    for split_name, _ in splits:
        df_res = all_results[split_name]
        fav_rows  = [(n, n_up, wr, p) for s, h, v, n, n_up, wr, med, p in table_rows
                     if s == split_name and h == 14 and v == "FAVORABLE"]
        unfav_rows = [(n, n_up, wr, p) for s, h, v, n, n_up, wr, med, p in table_rows
                      if s == split_name and h == 14 and v == "UNFAVORABLE"]
        fav_inverted  = fav_rows[0][2]  < 0.50 if fav_rows  else None
        unfav_inverted = unfav_rows[0][2] > 0.50 if unfav_rows else None
        fav_p   = fav_rows[0][3]   if fav_rows  else float("nan")
        unfav_p = unfav_rows[0][3] if unfav_rows else float("nan")
        holds = bool(fav_inverted) and bool(unfav_inverted)
        inversion_holds[split_name] = holds
        fav_n  = fav_rows[0][0]  if fav_rows  else 0
        unfav_n = unfav_rows[0][0] if unfav_rows else 0
        print(f"    {split_name:<5}: FAV win={fav_rows[0][2]:.0%} (n={fav_n}, p={fav_p:.3f})  "
              f"UNFAV win={unfav_rows[0][2]:.0%} (n={unfav_n}, p={unfav_p:.3f})  "
              f"→ {'INVERTED' if holds else 'NOT INVERTED'}")

    n_inverted = sum(inversion_holds.values())

    # ── Step 2: Backtest original vs inverted ────────────────────────────────
    print("\n[2/4] Backtest: original vs inverted signal mapping (14d horizon)...")
    print(f"\n  {'Split':<7} {'Strategy':<12} {'Return':>8}  {'B&H':>8}  "
          f"{'Alpha':>7}  {'Sharpe':>7}  {'Trades':>7}  {'Hold':>6}")
    print("  " + "─" * 68)

    for split_name, split_raw in splits:
        df_res = all_results[split_name]
        for invert, label in [(False, "original"), (True, "inverted")]:
            sig_df = _build_signal_df(df_res, raw, split_raw, 14, invert)
            sm = _backtest_summary(sig_df, f"{split_name}_{label}")
            print(f"  {split_name:<7} {label:<12} "
                  f"{sm['total_return_pct']:>+7.1f}%  "
                  f"{sm['buy_hold_return_pct']:>+7.1f}%  "
                  f"{sm['alpha']:>+6.1f}%  "
                  f"{sm['sharpe_ratio']:>+6.3f}  "
                  f"{sm['n_trades']:>7}  "
                  f"{sm['avg_hold_days']:>5.0f}d")

    # ── Step 3: Regime-conditional diagnosis ─────────────────────────────────
    print("\n[3/4] Regime-conditional breakdown (14d horizon, all splits combined)...")
    print(f"\n  {'Regime':<14} {'Verdict':<12} {'n':>4}  {'n_up':>5}  "
          f"{'Win%':>6}  {'p-value':>8}")
    print("  " + "─" * 56)

    col_v = "verdict_14d"
    col_u = "actual_up_14d"

    for verdict in ["FAVORABLE", "UNFAVORABLE"]:
        sub_v = all_df[all_df[col_v] == verdict]
        for regime in ["trend_up", "trend_down", "high_vol", "choppy"]:
            sub = sub_v[sub_v["regime"] == regime]
            n = len(sub)
            if n == 0:
                continue
            n_up = int(sub[col_u].sum())
            wr = n_up / n
            p = _pval(n_up, n)
            sig = " *" if p < 0.05 else ""
            print(f"  {regime:<14} {verdict:<12} {n:>4}  {n_up:>5}  "
                  f"{wr:>5.0%}  {p:>8.4f}{sig}")

    # Check regime-conditional inversion
    fav_bull = all_df[(all_df[col_v] == "FAVORABLE") & (all_df["regime"] == "trend_up")][col_u]
    fav_bear = all_df[(all_df[col_v] == "FAVORABLE") & (all_df["regime"].isin(["trend_down", "high_vol"]))][col_u]
    regime_conditional = False
    if len(fav_bull) >= 5 and len(fav_bear) >= 5:
        bull_wr = fav_bull.mean()
        bear_wr = fav_bear.mean()
        print(f"\n  FAVORABLE in trend_up: {bull_wr:.0%} win  (n={len(fav_bull)})")
        print(f"  FAVORABLE in bear/vol: {bear_wr:.0%} win  (n={len(fav_bear)})")
        regime_conditional = (bull_wr > 0.50 and bear_wr < 0.50)

    # ── Step 4: Verdict ──────────────────────────────────────────────────────
    print("\n[4/4] Verdict")
    print("=" * 70)

    fav_14_all  = [(n, n_up, wr, p) for s, h, v, n, n_up, wr, med, p in table_rows
                   if h == 14 and v == "FAVORABLE"]
    unfav_14_all = [(n, n_up, wr, p) for s, h, v, n, n_up, wr, med, p in table_rows
                    if h == 14 and v == "UNFAVORABLE"]

    all_fav_significant = all(p < 0.05 for _, _, _, p in fav_14_all if _ >= 5)
    all_unfav_significant = all(p < 0.05 for _, _, _, p in unfav_14_all if _ >= 5)

    if n_inverted == 3 and (all_fav_significant or all_unfav_significant):
        verdict = "a"
        print("Verdict (a): INVERSION IS REAL — holds across all 3 splits with statistical significance.")
        print("\nAction: Reverse the recommender's directional thresholds:")
        print("  - When analog win_rate >= 0.60 → issue UNFAVORABLE (was FAVORABLE)")
        print("  - When analog win_rate <= 0.40 → issue FAVORABLE (was UNFAVORABLE)")
        print("  - Re-enable directional verdicts in recommender.py")
        print("  - Update calibration disclaimer with measured accuracy numbers.")

    elif n_inverted >= 2 or regime_conditional:
        verdict = "b"
        print("Verdict (b): REGIME-CONDITIONAL — inversion pattern is inconsistent across splits.")
        if regime_conditional:
            print("\nDiagnosis: FAVORABLE works differently in bull vs bear regimes.")
            print("Action: A regime-gated variant may be viable —")
            print("  - In trend_down / high_vol: invert (FAVORABLE→SELL, UNFAVORABLE→BUY)")
            print("  - In trend_up / choppy: use original or NEUTRAL")
            print("  This variant needs full calibration testing before app integration.")
        else:
            print("\nDiagnosis: inversion holds in some splits but not all — unreliable.")
            print("Action: No directional signals re-enabled. Need more data or a different approach.")

    else:
        verdict = "c"
        print("Verdict (c): SAMPLE-SIZE ARTIFACT — inversion does not hold across all splits.")
        print("\nDiagnosis: the 0% FAVORABLE / 67% UNFAVORABLE result in the test set")
        print("  reflects the specific market conditions of that period, not a real inverse signal.")
        print("Action: No directional signals re-enabled. NEUTRAL-only mode stands.")

    print("=" * 70)
    return verdict


if __name__ == "__main__":
    main()
