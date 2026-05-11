"""Verdict engine — directional signals DISABLED as of May 2026.

May 2026 diagnostic findings (scripts/diag_*.py):
  The original 64.9% BUY accuracy was inflated by a feature scaling bias: the
  raw 'atr' value (dollar ATR) in FEATURE_COLS caused cosine similarity to
  systematically prefer 2024-era analogs (84.5% of pool), because ATR in 2024
  (~$3,000) is an order of magnitude larger than in 2019 (~$300), and
  StandardScaler normalization does not eliminate this cross-epoch drift.

  After removing 'atr' from FEATURE_COLS (src/features/engineering.py), the
  patched system was re-calibrated:
    train 14d:  62.2% (p<0.0001) — significant
    val   14d:  67.2% (p<0.0001) — significant
    test  14d:  56.5% (p=0.0822) — NOT statistically significant
  Forced-diversity counterfactual gap: 15pp (threshold for "bias fixed" is 5pp).

  Verdict (b): edge exists historically but does not hold on the current test
  window (Jan 2025 → May 2026, a BTC bear period of -13%). BUY_SIGNAL is not
  safe to trade on. App reverts to NEUTRAL-only mode until a future
  recalibration on a new test window demonstrates statistically significant edge.

Re-enablement checklist (do not remove this comment until all boxes are checked):
  [ ] New test window covers ≥12 months of out-of-sample data
  [ ] Test-set accuracy ≥ 60% with p < 0.05
  [ ] Forced-diversity gap ≤ 5pp (natural pool ≈ diverse pool)
  [ ] _DIRECTIONAL_SIGNALS_DISABLED flipped to False by hand after review

Calibrated constants (from patched phase55_calibration.py run, May 2026):
  target: +4.3% (median of analog positive outcomes)
  stop:   -9.4% (25th pct of all analog outcomes)
  NOTE: these values are INACTIVE while _DIRECTIONAL_SIGNALS_DISABLED = True.
  Do not use them for live trading until the re-enablement checklist is complete.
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

# Calibrated from patched phase55_calibration.py run (May 2026, atr-removed features)
# NOTE: these values are INACTIVE while directional signals are disabled.
# Do not use for live trading until the re-enablement checklist in the docstring is complete.
_CALIBRATED_TARGET_PCT = 0.043   # +4.3% — median of analog positive outcomes (patched May 2026)
_CALIBRATED_STOP_PCT   = -0.094  # -9.4% — 25th pct of all analog outcomes (patched May 2026)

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
    # Directional signals DISABLED (May 2026): test accuracy 56.5%, p=0.082 — not significant.
    # BUY_SIGNAL is forced unreachable. All inputs return NEUTRAL (or EXTREME_CAUTION in high_vol).
    # To re-enable: complete the checklist in the module docstring, remove this block,
    # and restore the buy_eligible logic below.
    verdict = VERDICT_NEUTRAL
    confidence = 0.5
    position_size_pct = 0
    suggested_target = None
    suggested_stop = None
    buy_reasoning: list[dict] = []

    if regime == "high_vol":
        confidence = round(min(1.0, rvol * 3), 3)
        verdict = VERDICT_EXTREME_CAUTION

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
        # This branch is unreachable while directional signals are disabled (May 2026).
        rationale = (
            f"BUY SIGNAL: In {n} similar past setups, Bitcoin's price pattern "
            f"looked bearish ({win_rate:.0%} of analogs showed losses). "
            f"Historically, when analogs are this bearish, price actually rose "
            f"64.9% of the time over the next {horizon} days — the opposite of "
            f"what the analogs predicted. "
            f"Regime: {regime_label}. RSI at {rsi_pct}th percentile. "
            f"Suggested position: {position_size_pct}% of budget. "
            f"Target: +{_CALIBRATED_TARGET_PCT:.1%} | Stop: {_CALIBRATED_STOP_PCT:.1%} | Max hold: 21 days."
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
            "Directional signals (BUY and FAVORABLE) are disabled as of May 2026. "
            "See module docstring for re-enablement criteria."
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
