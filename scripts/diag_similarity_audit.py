"""Step 2b: Feature-level contribution to recency bias via cosine similarity ablation."""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features.engineering import FEATURE_COLS, build_features
from src.features.regime import add_regime
from src.ingestion.fetcher import fetch_ohlcv
from src.signals.generator import generate_signals
from src.tuning.splits import split_data


def _year_hist(dates) -> dict[int, int]:
    counts: dict[int, int] = defaultdict(int)
    for d in dates:
        counts[d.year] += 1
    return dict(counts)


def _cosine_sim_top20(feat_matrix: np.ndarray, query_vec: np.ndarray, candidate_dates, n=20):
    q_norm = np.linalg.norm(query_vec)
    c_norms = np.linalg.norm(feat_matrix, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sims = feat_matrix @ query_vec / np.where(c_norms * q_norm > 0, c_norms * q_norm, np.nan)
    valid = np.isfinite(sims)
    top_idx = np.argsort(sims[valid])[-n:][::-1]
    valid_dates = np.array(candidate_dates)[valid]
    return valid_dates[top_idx], sims[valid][top_idx]


def main():
    print("Fetching and building features...")
    df_raw = fetch_ohlcv("BTC-USD", interval="1d")
    df_feat = add_regime(build_features(df_raw))
    df_sig = generate_signals(df_raw)

    _, _, df_test_raw = split_data(df_raw)
    test_start = df_test_raw.index[0]

    buy_dates = df_sig[(df_sig.index >= test_start) & (df_sig["signal"] == "BUY")].index.tolist()
    if not buy_dates:
        print("No BUY signals in test set.")
        return

    # Use the most recent BUY signal as query
    signal_date = buy_dates[-1]
    print(f"\nQuery: most recent BUY signal = {signal_date.date()}\n")

    lookback_days = 30
    min_time_gap_days = 180
    query_pos = df_feat.index.get_loc(signal_date)
    query_start = max(0, query_pos - lookback_days + 1)
    gap_cutoff = df_feat.index[max(0, query_pos - min_time_gap_days)]

    df_hist = df_feat.iloc[: query_pos + 1]
    feat_df = df_hist[FEATURE_COLS].dropna()

    # Candidates: bars before gap, with all features present
    cand_mask = feat_df.index < gap_cutoff
    cand_df = feat_df[cand_mask]
    query_window = feat_df[~cand_mask].iloc[-lookback_days:]

    scaler = StandardScaler()
    scaler.fit(cand_df.values)

    cand_scaled = scaler.transform(cand_df.values)
    query_mean_raw = query_window.values.mean(axis=0)

    # Hack: scale query using same scaler
    query_scaled = (query_mean_raw - scaler.mean_) / np.where(scaler.scale_ > 0, scaler.scale_, 1)

    ablations = {
        "Baseline (all 17 features)": list(range(len(FEATURE_COLS))),
        "Without 'atr'": [i for i, f in enumerate(FEATURE_COLS) if f != "atr"],
        "Without 'regime_encoded'": [i for i, f in enumerate(FEATURE_COLS) if f != "regime_encoded"],
        "Without 'atr' or 'regime_encoded'": [i for i, f in enumerate(FEATURE_COLS) if f not in ("atr", "regime_encoded")],
    }

    cand_dates = list(cand_df.index)

    for label, feat_idx in ablations.items():
        top_dates, top_sims = _cosine_sim_top20(
            cand_scaled[:, feat_idx],
            query_scaled[feat_idx],
            cand_dates,
        )
        hist = _year_hist(top_dates)
        print(f"--- {label} ---")
        for yr in sorted(hist):
            bar = "#" * hist[yr]
            print(f"  {yr}: {hist[yr]:3d}  {bar}")
        print()

    # Per-feature dot product decomposition: compare 2019 vs 2024 candidates
    print("=== Per-feature cosine contribution: mean 2019 candidates vs mean 2024 candidates ===")
    print(f"  {'Feature':<22}  {'2019 contrib':>14}  {'2024 contrib':>14}  {'Δ (2024-2019)':>14}")
    q = query_scaled
    q_norm = np.linalg.norm(q)

    idx_2019 = [i for i, d in enumerate(cand_dates) if d.year == 2019]
    idx_2024 = [i for i, d in enumerate(cand_dates) if d.year == 2024]

    if idx_2019 and idx_2024:
        mean_2019 = cand_scaled[idx_2019].mean(axis=0)
        mean_2024 = cand_scaled[idx_2024].mean(axis=0)
        norm_2019 = np.linalg.norm(mean_2019)
        norm_2024 = np.linalg.norm(mean_2024)

        for i, feat in enumerate(FEATURE_COLS):
            contrib_2019 = mean_2019[i] * q[i] / (norm_2019 * q_norm + 1e-9)
            contrib_2024 = mean_2024[i] * q[i] / (norm_2024 * q_norm + 1e-9)
            delta = contrib_2024 - contrib_2019
            flag = " <<<<" if abs(delta) > 0.01 else ""
            print(f"  {feat:<22}  {contrib_2019:>14.5f}  {contrib_2024:>14.5f}  {delta:>+14.5f}{flag}")
    else:
        print("  (insufficient 2019 or 2024 candidates for decomposition)")


if __name__ == "__main__":
    main()
