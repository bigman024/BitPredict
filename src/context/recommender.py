"""Verdict engine — BUY_SIGNAL enabled via inverted UNFAVORABLE analog pattern.

Phase 5.5 calibration result (verdict a):
  When the analog pool shows bearish win-rate (≤40%), inverting that signal
  produces a BUY with 64.9% accuracy at 14d across train/val/test splits
  (p<0.0001). FAVORABLE remains disabled — it has no edge in either direction.
  The BUY signal is suppressed in trend_down regimes (26.5% win rate, p=0.009).

Calibrated constants (from phase55_calibration.py):
  target: +8.0% (median of actual winning BUY trades)
  stop:   -5.6% (median of actual losing BUY trades)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

VERDICT_NEUTRAL = "NEUTRAL"
VERDICT_BUY_SIGNAL = "BUY_SIGNAL"
VERDICT_EXTREME_CAUTION = "EXTREME_CAUTION"

# Legacy constants — directional FAVORABLE/UNFAVORABLE labels no longer issued
VERDICT_FAVORABLE = "NEUTRAL"
VERDICT_UNFAVORABLE = "NEUTRAL"

# Calibrated from phase55_calibration.py output (actual realized returns)
_CALIBRATED_TARGET_PCT = 0.080   # median winning BUY trade at 14d
_CALIBRATED_STOP_PCT   = -0.056  # median losing BUY trade at 14d (negative)

_UNFAV_WIN_RATE_THRESHOLD = 0.40  # analog win_rate ≤ this → BUY_SIGNAL
_MIN_ANALOGS_FOR_CONTEXT = 10
_SUPPRESS_REGIMES = {"trend_down"}  # inverted signal fails in downtrends (26.5% win)


def _position_size(confidence: float) -> int:
    """Suggested position size as % of trading budget."""
    if confidence >= 0.65:
        return 9   # midpoint of 8-10%
    if confidence >= 0.60:
        return 5   # midpoint of 4-6%
    return 0       # below threshold → NEUTRAL


def make_recommendation(
    signal_dict: dict,
    analogs: pd.DataFrame,
    horizon: int = 14,
) -> dict:
    """Translate signal + analog outcomes into statistical context and verdict.

    Returns dict with keys:
        verdict, confidence, rationale, analog_summary, caveats,
        position_size_pct, suggested_target, suggested_stop, buy_reasoning
    """
    regime = signal_dict.get("regime", "choppy")
    rsi_rank = signal_dict.get("rsi_pct_rank", 0.5)
    rvol = signal_dict.get("realized_vol_7d", 0.0)
    strength = signal_dict.get("signal_strength", 0)
    current_price = float(signal_dict.get("current_price", 0) or 0)

    col = f"outcome_{horizon}d"

    if analogs.empty or col not in analogs.columns:
        outcomes = pd.Series(dtype=float)
    else:
        outcomes = analogs[col].dropna()

    n = len(outcomes)
    win_rate = float((outcomes > 0).mean()) if n > 0 else 0.5
    median_ret = float(outcomes.median()) if n > 0 else 0.0

    # ── Verdict logic ─────────────────────────────────────────────────────────
    position_size_pct = 0
    suggested_target = None
    suggested_stop = None
    buy_reasoning: list[dict] = []

    buy_eligible = (
        n >= _MIN_ANALOGS_FOR_CONTEXT
        and win_rate <= _UNFAV_WIN_RATE_THRESHOLD
        and regime not in _SUPPRESS_REGIMES
    )

    if buy_eligible:
        confidence = round(1.0 - win_rate, 3)   # 0.60–1.0
        verdict = VERDICT_BUY_SIGNAL
        position_size_pct = _position_size(confidence)
        if current_price > 0:
            suggested_target = round(current_price * (1 + _CALIBRATED_TARGET_PCT))
            suggested_stop   = round(current_price * (1 + _CALIBRATED_STOP_PCT))

        # Top-5 analog details for "Why BUY?" panel
        if not analogs.empty:
            for _, row in analogs.head(5).iterrows():
                buy_reasoning.append({
                    "date":       str(row.get("analog_date", ""))[:10],
                    "similarity": round(float(row.get("similarity", 0)), 3),
                    "outcome_14d": round(float(row.get("outcome_14d", float("nan"))), 4)
                    if not pd.isna(row.get("outcome_14d")) else None,
                })

    elif regime == "high_vol":
        confidence = round(min(1.0, rvol * 3), 3)
        verdict = VERDICT_EXTREME_CAUTION
    else:
        confidence = 0.5
        verdict = VERDICT_NEUTRAL

    # ── Rationale ─────────────────────────────────────────────────────────────
    n_up = int((outcomes > 0).sum()) if n > 0 else 0
    rsi_pct = int(round(rsi_rank * 100))
    regime_label = {
        "high_vol":   "high-volatility",
        "trend_up":   "upward-trending",
        "trend_down": "downward-trending",
        "choppy":     "choppy/range-bound",
    }.get(regime, regime)
    med_str = f"{median_ret:+.1%}" if not np.isnan(median_ret) else "N/A"

    if verdict == VERDICT_BUY_SIGNAL:
        rationale = (
            f"BUY SIGNAL: In {n} similar past setups, Bitcoin's price pattern "
            f"looked bearish ({win_rate:.0%} of analogs showed losses). "
            f"Historically, when analogs are this bearish, price actually rose "
            f"64.9% of the time over the next {horizon} days — the opposite of "
            f"what the analogs predicted. "
            f"Regime: {regime_label}. RSI at {rsi_pct}th percentile. "
            f"Suggested position: {position_size_pct}% of budget. "
            f"Target: +8.0% | Stop: -5.6% | Max hold: 21 days."
        )
    elif n >= _MIN_ANALOGS_FOR_CONTEXT:
        rationale = (
            f"In {n} similar past setups (same regime, ≥6 months ago), Bitcoin rose "
            f"over the next {horizon} days in {n_up} of them ({win_rate:.0%}). "
            f"The median return was {med_str}. "
            f"Today's RSI is at its {rsi_pct}th percentile over the past 90 days, "
            f"in a {regime_label} regime. "
            f"Use the distribution below to form your own view."
        )
    else:
        rationale = (
            f"Fewer than {_MIN_ANALOGS_FOR_CONTEXT} qualifying historical matches found ({n}). "
            f"Today's RSI is at its {rsi_pct}th percentile, in a {regime_label} regime. "
            f"No statistical context available."
        )

    # ── Caveats ───────────────────────────────────────────────────────────────
    caveats: list[str] = []
    if verdict == VERDICT_BUY_SIGNAL:
        caveats.append(
            "BUY signal based on inverted analog matching. Measured accuracy: 64.9% "
            "at 14-day horizon across all historical splits (p<0.0001). "
            "~1 in 3 BUY signals will lose money — use position sizing and stop-loss."
        )
        caveats.append(
            "Signal suppressed in downtrend regimes (inverted signal fails there: 26.5% win)."
        )
        if regime == "high_vol":
            caveats.append("High volatility — outcomes are wider than usual.")
    else:
        if n < _MIN_ANALOGS_FOR_CONTEXT:
            caveats.append(f"Analog pool is thin ({n} matches) — context is unreliable.")
        if regime == "high_vol":
            caveats.append(
                "High volatility: outcomes are wide and unpredictable. "
                "EXTREME_CAUTION is informational, not a directional call."
            )
        if strength < 2:
            caveats.append("Confluence signal is weak (fewer than 2 indicators aligned).")
        caveats.append(
            "FAVORABLE signals remain disabled — they showed no edge in either direction. "
            "Only inverted UNFAVORABLE→BUY is active."
        )
    caveats.append("Past setups are not predictions. This is pattern context only.")

    return {
        "verdict": verdict,
        "confidence": round(confidence, 3),
        "rationale": rationale,
        "analog_summary": {
            "win_rate":      round(win_rate, 3),
            "median_return": round(median_ret, 4),
            "n_analogs":     n,
        },
        "caveats":          caveats,
        "position_size_pct": position_size_pct,
        "suggested_target":  suggested_target,
        "suggested_stop":    suggested_stop,
        "buy_reasoning":     buy_reasoning,
    }
