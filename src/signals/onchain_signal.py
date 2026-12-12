"""On-chain accumulation/distribution signal generator.

Produces a composite accumulation_score from normalized on-chain features built
by src.features.onchain.build_onchain_features(). The score is a weighted sum
of individual z-scored metrics; positive weights = accumulation evidence, negative
weights = distribution evidence.

Default weights are starting points for grid search on the training set only.
See scripts/onchain_calibration.py for the full optimization pipeline.

Usage:
    from src.signals.onchain_signal import OnchainParams, generate_onchain_signals

    params = OnchainParams()  # or optimized params from calibration
    df_signals = generate_onchain_signals(df_price, df_onchain, params)
    # df_signals has columns: signal, accumulation_score, rationale
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.onchain import build_onchain_features

# Exported for tests
BUY_SIGNAL = "BUY"
SELL_SIGNAL = "SELL"
NEUTRAL_SIGNAL = "NEUTRAL"


@dataclass
class OnchainParams:
    """Tunable weights and thresholds for the accumulation/distribution signal."""
    # Feature weights — positive = accumulation evidence, negative = distribution
    w_active_addr_30d:  float = 0.20
    w_active_addr_365d: float = 0.15
    w_tx_volume_price:  float = 0.20
    w_nvt:              float = -0.15   # low NVT = accumulation → invert sign
    w_hash_rate:        float = 0.10
    w_price_vol_div:    float = 0.10
    w_tx_velocity:      float = -0.10  # high velocity = distribution → invert sign
    # Thresholds
    buy_threshold:  float = 1.5
    sell_threshold: float = -1.5


def compute_accumulation_score(
    df_features: pd.DataFrame,
    params: OnchainParams,
) -> pd.Series:
    """Compute weighted composite accumulation score from feature DataFrame.

    Args:
        df_features: Output of build_onchain_features() — normalized features.
        params:      OnchainParams with weights and thresholds.

    Returns:
        pd.Series with the composite score indexed to df_features.
    """
    p = params
    score = pd.Series(np.nan, index=df_features.index, dtype=float)

    components: list[tuple[str, float]] = [
        ("active_addresses_zscore_30d",        p.w_active_addr_30d),
        ("active_addresses_zscore_365d",        p.w_active_addr_365d),
        ("tx_volume_to_price_ratio_zscore",     p.w_tx_volume_price),
        ("nvt_ratio_zscore",                    p.w_nvt),
        ("hash_rate_change_30d",                p.w_hash_rate),
        ("price_to_volume_divergence_30d",      p.w_price_vol_div),
        ("tx_velocity_zscore",                  p.w_tx_velocity),
    ]

    weighted_sum = pd.Series(0.0, index=df_features.index)
    weight_present = pd.Series(0.0, index=df_features.index)

    for col, weight in components:
        if col not in df_features.columns:
            continue
        s = df_features[col].fillna(0.0)
        # Track where the feature was actually available (not NaN before fill)
        avail = df_features[col].notna().astype(float)
        weighted_sum += s * weight
        weight_present += avail * abs(weight)

    # Rescale by fraction of weight actually present (avoids bias on early rows)
    total_abs_weight = sum(abs(w) for _, w in components)
    with np.errstate(invalid="ignore", divide="ignore"):
        fraction_present = weight_present / total_abs_weight
    # Require at least 50% of weight to be present to emit a non-NaN score
    score = weighted_sum.where(fraction_present >= 0.5, other=np.nan)

    return score


def generate_onchain_signals(
    df_price: pd.DataFrame,
    df_onchain: pd.DataFrame,
    params: OnchainParams | None = None,
) -> pd.DataFrame:
    """Generate BUY/SELL/NEUTRAL signals from on-chain accumulation score.

    Args:
        df_price:   Daily OHLCV DataFrame (must have 'close').
        df_onchain: Output of fetch_onchain().
        params:     OnchainParams. Uses defaults when None.

    Returns:
        DataFrame with columns:
          signal            'BUY' | 'SELL' | 'NEUTRAL'
          accumulation_score float (NaN for early rows with insufficient data)
          rationale         str describing which factors drove the score
    """
    p = params or OnchainParams()

    df_feat = build_onchain_features(df_price, df_onchain)
    score = compute_accumulation_score(df_feat, p)

    signals, rationales = [], []

    for i in range(len(score)):
        s = score.iloc[i]
        if np.isnan(s):
            signals.append(NEUTRAL_SIGNAL)
            rationales.append("insufficient data")
            continue

        if s > p.buy_threshold:
            sig = BUY_SIGNAL
            rationale = _build_rationale(df_feat, i, s, "accumulation")
        elif s < p.sell_threshold:
            sig = SELL_SIGNAL
            rationale = _build_rationale(df_feat, i, s, "distribution")
        else:
            sig = NEUTRAL_SIGNAL
            rationale = f"score={s:.2f} (threshold ±{p.buy_threshold})"

        signals.append(sig)
        rationales.append(rationale)

    out = df_price.copy()
    out["signal"] = signals
    out["accumulation_score"] = score.values
    out["rationale"] = rationales
    return out


def _build_rationale(df_feat: pd.DataFrame, i: int, score: float, direction: str) -> str:
    """Build a short human-readable rationale string for the signal."""
    parts = [f"score={score:.2f} ({direction})"]

    _checked = [
        ("active_addresses_zscore_30d", "addr_30d"),
        ("active_addresses_zscore_365d", "addr_365d"),
        ("nvt_ratio_zscore", "nvt"),
        ("tx_velocity_zscore", "velocity"),
        ("hash_rate_change_30d", "hash_rate"),
    ]
    for col, label in _checked:
        if col in df_feat.columns:
            v = df_feat[col].iloc[i]
            if not np.isnan(v):
                parts.append(f"{label}={v:.2f}")

    return ", ".join(parts)
