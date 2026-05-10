"""Rule-based rally-detector / momentum signal generator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.engineering import build_features
from src.features.regime import add_regime
from src.signals.indicators import add_indicators


@dataclass
class MomentumParams:
    vol_threshold: float = 1.2       # volume vs 20d avg required to confirm rally
    mom_pct_cutoff: float = 0.70     # 7d return must exceed this rolling-90d quantile
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal_period: int = 9


def generate_momentum_signals(
    df_raw: pd.DataFrame,
    params: MomentumParams | None = None,
) -> pd.DataFrame:
    """Return df_raw with signal / signal_strength / rationale columns added.

    Buy: all 6 conditions met (AND logic).
    Sell: any exit condition fires (OR logic).
    Hard stop / profit target / time stop are handled by the backtest engine.
    """
    if params is None:
        params = MomentumParams()

    # Indicators for the chosen MACD variant
    df = add_indicators(
        df_raw,
        macd_fast=params.macd_fast,
        macd_slow=params.macd_slow,
        macd_signal_period=params.macd_signal_period,
    )

    # Feature engineering (mom_7d, vol_ratio, regime, etc.)
    df = add_regime(build_features(df))

    # ── Pre-compute buy condition components ──────────────────────────────

    # 1. 7-day return positive
    mom7 = df["mom_7d"]
    c1 = mom7 > 0

    # 2. 7-day return in top N% of rolling 90-day distribution
    mom7_quantile = mom7.rolling(90, min_periods=30).quantile(params.mom_pct_cutoff)
    c2 = mom7 > mom7_quantile

    # 3. Volume ratio above threshold
    c3 = df["vol_ratio"] > params.vol_threshold

    # 4. MACD histogram just turned positive (crossover from ≤0 to >0)
    hist = df["macd_hist"]
    c4 = (hist > 0) & (hist.shift(1) <= 0)

    # 5. Regime is trend_up, OR was trend_up 5 bars ago while now choppy (transition)
    regime = df["regime"]
    c5 = (regime == "trend_up") | (
        (regime == "choppy") & (regime.shift(5) == "trend_up")
    )

    # 6. 20-day MA slope positive (single bar)
    sma20 = df["close"].rolling(20, min_periods=10).mean()
    c6 = sma20.diff(1) > 0

    buy = c1 & c2 & c3 & c4 & c5 & c6

    # ── Sell conditions (OR logic) ────────────────────────────────────────

    # S1. 7d return negative AND MACD hist just turned negative
    s1 = (mom7 < 0) & (hist < 0) & (hist.shift(1) >= 0)

    # S2. Regime flipped to trend_down
    s2 = regime == "trend_down"

    sell = s1 | s2

    # ── Build signal series ───────────────────────────────────────────────
    signal = pd.Series("HOLD", index=df.index)
    signal[buy] = "BUY"
    signal[sell & ~buy] = "SELL"

    # Signal strength: count of buy conditions satisfied (0–6), scaled to 0–3
    strength_raw = (
        c1.astype(int) + c2.astype(int) + c3.astype(int) +
        c4.astype(int) + c5.astype(int) + c6.astype(int)
    )
    signal_strength = (strength_raw / 2).round().clip(0, 3).astype(int)

    # Rationale string
    def _rationale(row_idx):
        parts = []
        if c1.iloc[row_idx]:
            parts.append("mom7>0")
        if c2.iloc[row_idx]:
            parts.append(f"mom7>p{int(params.mom_pct_cutoff*100)}")
        if c3.iloc[row_idx]:
            parts.append(f"vol>{params.vol_threshold}x")
        if c4.iloc[row_idx]:
            parts.append("MACD↑")
        if c5.iloc[row_idx]:
            parts.append("regime_up")
        if c6.iloc[row_idx]:
            parts.append("MA20↑")
        return "+".join(parts) if parts else "HOLD"

    rationale = pd.Series(
        [_rationale(i) for i in range(len(df))], index=df.index
    )

    result = df_raw.copy()
    result["signal"] = signal.values
    result["signal_strength"] = signal_strength.values
    result["rationale"] = rationale.values
    return result
