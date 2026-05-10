"""Calibration backtest: how accurate are BitPredict verdicts on the historical test set?

Runs on the Phase 3 test set (chronological last 20% of data).
For each bar with sufficient future data, generates a verdict using only past data.
Reports: per-verdict actual win rate, median return, and calibration error.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from src.analogs.matcher import find_analogs
from src.context.recommender import make_recommendation
from src.features.engineering import FEATURE_COLS, build_features
from src.features.regime import add_regime
from src.ingestion.fetcher import fetch_ohlcv
from src.signals.generator import generate_signals
from src.strategy import TUNED_CONFIG
from src.tuning.splits import split_data

HORIZON = 14
N_ANALOGS = 20


def _signal_for_bar(df_feat: pd.DataFrame, df_raw: pd.DataFrame, i: int) -> dict:
    """Build a minimal signal dict for bar i using only data up to bar i."""
    feat = df_feat.iloc[i]
    raw = df_raw.iloc[i]
    sig_df = generate_signals(df_raw.iloc[: i + 1], TUNED_CONFIG)
    last_sig = sig_df.iloc[-1]
    return {
        "signal": last_sig["signal"],
        "signal_strength": int(last_sig["signal_strength"]),
        "regime": str(feat.get("regime", "choppy")),
        "rsi_pct_rank": float(feat.get("rsi_pct_rank", 0.5)),
        "realized_vol_7d": float(feat.get("realized_vol_7d", 0.0)),
    }


def main():
    print("=" * 60)
    print("BitPredict — Calibration Backtest")
    print("=" * 60)

    print("\nLoading data...")
    raw = fetch_ohlcv("BTC-USD", interval="1d", period="max", source="binance")
    df_feat = add_regime(build_features(raw))
    _, _, test_raw = split_data(raw)
    test_feat = df_feat.loc[test_raw.index]

    print(f"Test set: {test_feat.index[0].date()} → {test_feat.index[-1].date()} "
          f"({len(test_feat)} bars)")
    print(f"Evaluating each bar with ≥{HORIZON}d future data...\n")

    results = []
    analog_snapshots = {}   # date → analogs df, saved for FAVORABLE bars
    cols = [c for c in FEATURE_COLS if c in df_feat.columns]

    # Bars in the test set where we have HORIZON days of future data
    close = raw["close"]
    eval_indices = [
        i for i, dt in enumerate(df_feat.index)
        if dt in test_feat.index and i + HORIZON < len(df_feat)
    ]

    for pos, i in enumerate(eval_indices):
        if pos % 20 == 0:
            print(f"  Processing bar {pos + 1}/{len(eval_indices)}...", end="\r")

        try:
            # Only use data available up to bar i
            sub_feat = df_feat.iloc[: i + 1]
            sub_raw = raw.iloc[: i + 1]

            sig = _signal_for_bar(df_feat, raw, i)
            analogs = find_analogs(sub_feat, cols, n_analogs=N_ANALOGS)
            rec = make_recommendation(sig, analogs, horizon=HORIZON)

            entry_price = float(raw["close"].iloc[i])
            future_price = float(raw["close"].iloc[i + HORIZON])
            actual_outcome = (future_price - entry_price) / entry_price

            row = {
                "date": df_feat.index[i],
                "verdict": rec["verdict"],
                "predicted_win_rate": rec["analog_summary"]["win_rate"],
                "actual_up": 1 if actual_outcome > 0 else 0,
                "actual_return": actual_outcome,
                "regime": sig.get("regime", "?"),
            }
            results.append(row)
            if rec["verdict"] == "FAVORABLE":
                analog_snapshots[df_feat.index[i]] = analogs
        except Exception:
            continue

    print(f"\n  Done. Evaluated {len(results)} bars.\n")

    if not results:
        print("No results — test set too short for calibration.")
        return

    df_res = pd.DataFrame(results)

    print("─" * 60)
    print(f"{'Verdict':<20} {'n':>4}  {'Pred Win%':>9}  {'Actual Win%':>11}  {'Median Ret':>10}  {'Cal Error':>9}")
    print("─" * 60)

    for verdict in ["FAVORABLE", "UNFAVORABLE", "NEUTRAL", "EXTREME_CAUTION"]:
        subset = df_res[df_res["verdict"] == verdict]
        if subset.empty:
            continue
        n = len(subset)
        pred_wr = subset["predicted_win_rate"].mean()
        actual_wr = subset["actual_up"].mean()
        median_ret = subset["actual_return"].median()
        cal_err = abs(pred_wr - actual_wr)
        flag = "  ⚠" if cal_err > 0.15 else ""
        print(f"{verdict:<20} {n:>4}  {pred_wr:>9.1%}  {actual_wr:>11.1%}  "
              f"{median_ret:>+10.1%}  {cal_err:>9.3f}{flag}")

    print("─" * 60)
    overall_wr = df_res["actual_up"].mean()
    print(f"\nOverall actual win rate (buy-and-hold baseline): {overall_wr:.1%}")
    print("\nInterpretation: When BitPredict says FAVORABLE, actual_win% shows")
    print("how often Bitcoin was higher 14 days later in historical test data.")

    # ── Diagnosis: what analogs drove the FAVORABLE failures? ────────────
    favorable_fails = df_res[(df_res["verdict"] == "FAVORABLE") & (df_res["actual_up"] == 0)]
    if not favorable_fails.empty and analog_snapshots:
        print("\n" + "─" * 60)
        print("DIAGNOSIS — FAVORABLE failures (actual went DOWN)")
        print("─" * 60)

        all_analog_dates = []
        for bar_date, analogs_df in analog_snapshots.items():
            row = df_res[df_res["date"] == bar_date]
            if row.empty or row.iloc[0]["actual_up"] == 1:
                continue
            actual_ret = row.iloc[0]["actual_return"]
            regime = row.iloc[0]["regime"]
            print(f"\n  Bar date: {str(bar_date)[:10]}  regime={regime}  actual_14d={actual_ret:+.1%}")
            print(f"  Top 5 analogs:")
            top5 = analogs_df.head(5)
            for _, ar in top5.iterrows():
                ad = str(ar["analog_date"])[:10]
                sim = ar["similarity"]
                out = ar.get(f"outcome_{HORIZON}d", float("nan"))
                # Regime of the analog bar
                if ad in df_feat.index.strftime("%Y-%m-%d"):
                    analog_regime = df_feat.loc[df_feat.index.strftime("%Y-%m-%d") == ad, "regime"]
                    ar_regime = analog_regime.iloc[0] if not analog_regime.empty else "?"
                else:
                    ar_regime = "?"
                print(f"    {ad}  sim={sim:.3f}  outcome={out:+.1%}  analog_regime={ar_regime}")
            if not analogs_df.empty:
                all_analog_dates.extend(analogs_df["analog_date"].tolist())

        # Temporal concentration
        if all_analog_dates:
            all_analog_dates = pd.to_datetime(all_analog_dates)
            pre_2022 = (all_analog_dates.year < 2022).sum()
            post_2022 = (all_analog_dates.year >= 2022).sum()
            total = len(all_analog_dates)
            print(f"\n  Analog temporal concentration (FAVORABLE failures):")
            print(f"    Before 2022: {pre_2022}/{total} ({pre_2022/total:.0%})")
            print(f"    2022+:       {post_2022}/{total} ({post_2022/total:.0%})")

    print("=" * 60)


if __name__ == "__main__":
    main()
