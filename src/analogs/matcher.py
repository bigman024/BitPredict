"""Historical analog matcher: find past market conditions similar to today's."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def find_analogs(
    df: pd.DataFrame,
    feature_cols: list[str],
    lookback_days: int = 30,
    n_analogs: int = 20,
    outcome_horizons: list[int] | None = None,
    require_same_regime: bool = True,
    min_time_gap_days: int = 180,
    min_analogs: int = 15,
) -> pd.DataFrame:
    """Return the n most similar historical windows to the current market context.

    Args:
        df:                  Feature-engineered DataFrame (add_regime(build_features(...))).
        feature_cols:        Feature columns to use for similarity.
        lookback_days:       Number of recent bars to average for the query vector.
        n_analogs:           Number of analogs to return.
        outcome_horizons:    Days-forward for outcome calculation (default [7, 14, 21]).
        require_same_regime: If True, restrict candidates to same regime as today.
                             Falls back to no filtering if too few candidates survive.
        min_time_gap_days:   Minimum calendar days between the last candidate bar and
                             the first query bar. Prevents "looks like last month" matches
                             (diagnosis showed 35-day-old analogs causing FAVORABLE failures).
        min_analogs:         Minimum qualifying candidates required; returns empty DataFrame
                             if fewer found (caller treats as NEUTRAL).

    Returns DataFrame with columns:
        analog_date, similarity, outcome_7d, outcome_14d, outcome_21d
    """
    if outcome_horizons is None:
        outcome_horizons = [7, 14, 21]

    max_horizon = max(outcome_horizons)
    empty = pd.DataFrame(
        columns=["analog_date", "similarity"] + [f"outcome_{h}d" for h in outcome_horizons]
    )

    # Only use feature cols present in df
    cols = [c for c in feature_cols if c in df.columns]
    feat = df[cols].copy()
    feat = feat.dropna()

    n = len(feat)
    query_start = n - lookback_days
    candidate_end = n - max_horizon  # bars with known future outcomes

    if candidate_end <= lookback_days or query_start <= 0:
        return empty

    # ── Determine valid candidate range ──────────────────────────────────

    # Time-gap filter: exclude analogs less than min_time_gap_days before query window
    query_first_date = feat.index[query_start]
    min_candidate_date = query_first_date - pd.Timedelta(days=min_time_gap_days)

    # Raw candidate pool (after time-gap)
    all_candidate_indices = [
        i for i in range(lookback_days, candidate_end)
        if feat.index[i] <= min_candidate_date
    ]

    if len(all_candidate_indices) < min_analogs:
        return empty

    # Regime of query window (modal regime over last lookback_days)
    current_regime: str | None = None
    if require_same_regime and "regime" in df.columns:
        regime_series = df["regime"].reindex(feat.index)
        query_regimes = regime_series.iloc[query_start:]
        if not query_regimes.dropna().empty:
            current_regime = query_regimes.dropna().mode().iloc[0]

    # ── Scale features ────────────────────────────────────────────────────
    scaler = StandardScaler()
    scaler.fit(feat.iloc[:query_start].values)
    feat_scaled = scaler.transform(feat.values)

    query_vec = feat_scaled[query_start:].mean(axis=0)

    # ── Build candidate vectors ───────────────────────────────────────────
    regime_col = df["regime"].reindex(feat.index) if "regime" in df.columns else None

    def _build_candidates(idx_list: list[int]):
        c_idx, c_vecs = [], []
        for i in idx_list:
            window_vec = feat_scaled[i - lookback_days:i].mean(axis=0)
            c_idx.append(i)
            c_vecs.append(window_vec)
        return c_idx, c_vecs

    # Attempt 1: same-regime candidates
    if current_regime is not None and regime_col is not None:
        regime_candidates = [
            i for i in all_candidate_indices
            if regime_col.iloc[i] == current_regime
        ]
        if len(regime_candidates) >= min_analogs:
            candidate_indices, candidate_vecs = _build_candidates(regime_candidates)
        else:
            # Fall back: use all time-gap-filtered candidates
            candidate_indices, candidate_vecs = _build_candidates(all_candidate_indices)
    else:
        candidate_indices, candidate_vecs = _build_candidates(all_candidate_indices)

    if len(candidate_vecs) < min_analogs:
        return empty

    # ── Cosine similarity ─────────────────────────────────────────────────
    candidate_matrix = np.array(candidate_vecs)
    q_norm = np.linalg.norm(query_vec)
    c_norms = np.linalg.norm(candidate_matrix, axis=1)
    valid_mask = (q_norm > 0) & (c_norms > 0)

    similarities = np.zeros(len(candidate_matrix))
    if valid_mask.any():
        similarities[valid_mask] = (
            candidate_matrix[valid_mask] @ query_vec / (c_norms[valid_mask] * q_norm)
        )

    top_idx = np.argsort(similarities)[::-1][:n_analogs]

    # ── Build output ──────────────────────────────────────────────────────
    rows = []
    close = df["close"].values
    orig_index = feat.index

    for rank_i in top_idx:
        feat_bar_i = candidate_indices[rank_i]
        sim = float(similarities[rank_i])
        analog_date = orig_index[feat_bar_i]
        entry_price = close[feat_bar_i]

        row = {"analog_date": analog_date, "similarity": round(sim, 4)}
        for h in outcome_horizons:
            future_i = feat_bar_i + h
            if future_i < len(close) and entry_price > 0:
                outcome = (close[future_i] - entry_price) / entry_price
                row[f"outcome_{h}d"] = round(float(outcome), 4)
            else:
                row[f"outcome_{h}d"] = float("nan")
        rows.append(row)

    result = pd.DataFrame(rows).reset_index(drop=True)
    return result if len(result) >= min_analogs else empty
