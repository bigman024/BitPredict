"""Step 3: Forced-diversity counterfactual backtest vs. original 64.9% accuracy."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.analogs.matcher import find_analogs
from src.features.engineering import FEATURE_COLS, build_features
from src.features.regime import add_regime
from src.ingestion.fetcher import fetch_ohlcv
from src.signals.generator import generate_signals
from src.tuning.splits import split_data

_UNFAV_WIN_RATE_THRESHOLD = 0.40
_HORIZON = 14

_ERA_BUCKETS = [
    ("2019-2020", 2019, 2020),
    ("2021-2022", 2021, 2022),
    ("2023",      2023, 2023),
    ("2024-2025", 2024, 2025),
]
_N_PER_ERA = 5


def _outcome(df_raw: pd.DataFrame, analog_date, horizon: int) -> float | None:
    try:
        pos = df_raw.index.get_loc(analog_date)
    except KeyError:
        return None
    if pos + horizon >= len(df_raw):
        return None
    close = df_raw["close"]
    return float((close.iloc[pos + horizon] - close.iloc[pos]) / close.iloc[pos])


def _find_analogs_forced_diverse(
    df_feat: pd.DataFrame,
    df_raw: pd.DataFrame,
    signal_date,
    feature_cols: list[str],
    n_per_era: int = _N_PER_ERA,
    horizon: int = _HORIZON,
    min_time_gap_days: int = 180,
    lookback_days: int = 30,
) -> pd.DataFrame:
    query_pos = df_feat.index.get_loc(signal_date)
    query_start = max(0, query_pos - lookback_days + 1)
    gap_cutoff = df_feat.index[max(0, query_pos - min_time_gap_days)]

    feat_df = df_feat[feature_cols].dropna()
    cand_df = feat_df[feat_df.index < gap_cutoff]
    query_window = feat_df.iloc[query_start : query_pos + 1]

    if len(cand_df) < 10 or len(query_window) == 0:
        return pd.DataFrame()

    scaler = StandardScaler()
    scaler.fit(cand_df.values)
    cand_scaled = scaler.transform(cand_df.values)
    query_vec = (query_window.values.mean(axis=0) - scaler.mean_) / np.where(scaler.scale_ > 0, scaler.scale_, 1)

    q_norm = np.linalg.norm(query_vec)

    rows = []
    for era_label, yr_start, yr_end in _ERA_BUCKETS:
        era_mask = np.array([(yr_start <= d.year <= yr_end) for d in cand_df.index])
        era_idx = np.where(era_mask)[0]
        if len(era_idx) == 0:
            continue

        era_scaled = cand_scaled[era_idx]
        era_dates = np.array(list(cand_df.index))[era_idx]
        c_norms = np.linalg.norm(era_scaled, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            sims = era_scaled @ query_vec / np.where(c_norms * q_norm > 0, c_norms * q_norm, np.nan)

        valid = np.isfinite(sims)
        if not valid.any():
            continue

        top_k = min(n_per_era, int(valid.sum()))
        top_local = np.argsort(sims[valid])[-top_k:][::-1]
        top_global = np.where(valid)[0][top_local]

        for li in top_global:
            ad = era_dates[li]
            outcome = _outcome(df_raw, ad, horizon)
            rows.append({
                "analog_date": ad,
                "era": era_label,
                "similarity": round(float(sims[li]), 4),
                f"outcome_{horizon}d": round(outcome, 4) if outcome is not None else np.nan,
            })

    return pd.DataFrame(rows)


def _eval_accuracy(
    df_feat: pd.DataFrame,
    df_raw: pd.DataFrame,
    buy_dates,
    use_forced_diverse: bool,
) -> dict:
    results = []

    for signal_date in buy_dates:
        if use_forced_diverse:
            analogs = _find_analogs_forced_diverse(df_feat, df_raw, signal_date, FEATURE_COLS)
        else:
            query_pos = df_feat.index.get_loc(signal_date)
            df_hist = df_feat.iloc[: query_pos + 1]
            analogs = find_analogs(df_hist, FEATURE_COLS, n_analogs=20, require_same_regime=True)

        if analogs.empty or len(analogs) < 10:
            continue

        outcome_col = f"outcome_{_HORIZON}d"
        if outcome_col not in analogs.columns:
            continue

        valid_outcomes = analogs[outcome_col].dropna()
        if len(valid_outcomes) < 5:
            continue

        win_rate = float((valid_outcomes > 0).mean())

        # Inverted logic: if analog pool is bearish, it's a BUY signal
        if win_rate > _UNFAV_WIN_RATE_THRESHOLD:
            continue  # no BUY signal issued

        # Now check: did the actual 14d outcome win?
        try:
            signal_pos = df_raw.index.get_loc(signal_date)
        except KeyError:
            continue
        if signal_pos + _HORIZON >= len(df_raw):
            continue

        actual_return = float(
            (df_raw["close"].iloc[signal_pos + _HORIZON] - df_raw["close"].iloc[signal_pos])
            / df_raw["close"].iloc[signal_pos]
        )
        results.append({"signal_date": signal_date, "actual_return": actual_return, "analog_win_rate": win_rate})

    if not results:
        return {"n": 0, "accuracy": float("nan"), "p_value": float("nan"), "expectancy": float("nan")}

    df_res = pd.DataFrame(results)
    wins = int((df_res["actual_return"] > 0).sum())
    n = len(df_res)
    bt = binomtest(wins, n, p=0.5, alternative="greater")
    return {
        "n": n,
        "accuracy": wins / n,
        "p_value": bt.pvalue,
        "expectancy": float(df_res["actual_return"].mean()),
    }


def main():
    print("Fetching data and building features...")
    df_raw = fetch_ohlcv("BTC-USD", interval="1d")
    df_feat = add_regime(build_features(df_raw))
    df_sig = generate_signals(df_raw)

    _, _, df_test_raw = split_data(df_raw)
    test_start = df_test_raw.index[0]

    buy_dates = df_sig[(df_sig.index >= test_start) & (df_sig["signal"] == "BUY")].index.tolist()
    print(f"Test set start: {test_start.date()}  |  BUY signals: {len(buy_dates)}\n")

    print("Running original analog calibration on test set...")
    orig = _eval_accuracy(df_feat, df_raw, buy_dates, use_forced_diverse=False)

    print("Running forced-diversity calibration on test set...")
    forced = _eval_accuracy(df_feat, df_raw, buy_dates, use_forced_diverse=True)

    print("\n=== Forced-Diversity Counterfactual ===")
    print(f"{'':30}  {'N signals':>10}  {'Accuracy':>10}  {'p-value':>10}  {'E[return]':>10}")

    def fmt(r):
        n = r["n"]
        acc = f"{r['accuracy']:.1%}" if n else "N/A"
        pv = f"{r['p_value']:.4f}" if n else "N/A"
        exp = f"{r['expectancy']:.2%}" if n else "N/A"
        return n, acc, pv, exp

    o_n, o_acc, o_pv, o_exp = fmt(orig)
    f_n, f_acc, f_pv, f_exp = fmt(forced)

    print(f"  {'Original calibration':<28}  {o_n:>10}  {o_acc:>10}  {o_pv:>10}  {o_exp:>10}")
    print(f"  {'Forced-diversity':<28}  {f_n:>10}  {f_acc:>10}  {f_pv:>10}  {f_exp:>10}")

    print("\nInterpretation:")
    if forced["n"] == 0:
        print("  No BUY signals issued under forced-diversity — analog win-rates all above threshold.")
        return

    fd_acc = forced["accuracy"]
    orig_acc = orig["accuracy"] if orig["n"] else 0.649

    if fd_acc >= 0.60:
        verdict = "BENIGN — system finds genuine patterns; 2024 recency is benign regime clustering."
    elif fd_acc >= 0.55:
        verdict = "MARGINAL — modest degradation; edge may be partially regime-conditional."
    else:
        verdict = "STRUCTURAL BIAS — edge is regime-conditional; 2024 analogs are doing the heavy lifting."

    delta = fd_acc - orig_acc
    print(f"  Accuracy delta (forced - original): {delta:+.1%}")
    print(f"  Assessment: {verdict}")


if __name__ == "__main__":
    main()
