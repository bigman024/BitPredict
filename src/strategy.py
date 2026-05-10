"""Clean strategy API for the desktop app's signal panel.

Import this module — do not import from src.signals.generator directly in the app.

Phase 3 verdict (b): regime-filtered baseline in app, ML as optional overlay.
"""

from __future__ import annotations

from datetime import datetime

from src.features.engineering import build_features
from src.features.regime import add_regime
from src.ingestion.fetcher import fetch_ohlcv
from src.signals.generator import StrategyParams, generate_signals

__all__ = [
    "StrategyParams",
    "BASELINE_CONFIG",
    "TUNED_CONFIG",
    "get_current_signal",
]

# Original Phase 2 defaults
BASELINE_CONFIG = StrategyParams(
    rsi_period=14,
    rsi_buy=35,
    rsi_sell=65,
    macd_fast=12,
    macd_slow=26,
    macd_signal_period=9,
    bb_period=20,
    bb_std=2.0,
    bb_buy_pct=0.20,
    bb_sell_pct=0.80,
    min_confluence=2,
)

# Phase 2.5 tuning reverted to baseline (verdict b — ceiling hit)
TUNED_CONFIG = StrategyParams(
    rsi_period=14,
    rsi_buy=35,
    rsi_sell=65,
    macd_fast=12,
    macd_slow=26,
    macd_signal_period=9,
    bb_period=20,
    bb_std=2.0,
    bb_buy_pct=0.2,
    bb_sell_pct=0.8,
    min_confluence=2,
)

# Regime reliability notes shown to the user in the desktop app
_REGIME_NOTES = {
    "high_vol":   "High-volatility regime — signal reliability reduced, widen stops",
    "trend_up":   "Trending up regime — bias toward BUY signals, tighter sell stops",
    "trend_down": "Trending down regime — bias toward SELL signals, defensive posture",
    "choppy":     "Choppy/range-bound regime — confluence signals most reliable here",
}

# ATR multipliers for suggested target and stop (based on Phase 2 backtest distributions)
_TARGET_ATR = 3.0  # P90 winner: price moved ~3 ATRs in winning trades
_STOP_ATR = 1.5    # P10 loser: cut at ~1.5 ATRs adverse move


def get_current_signal(
    ticker: str = "BTC-USD",
    interval: str = "1d",
    config: StrategyParams = TUNED_CONFIG,
    force_refresh: bool = False,
) -> dict:
    """Return the current BTC signal for the desktop app's signal panel.

    Args:
        ticker:        Asset ticker
        interval:      Candle interval ("1h" | "4h" | "1d")
        config:        StrategyParams to use (TUNED_CONFIG or BASELINE_CONFIG)
        force_refresh: Skip cache and re-fetch

    Returns dict with keys:
        signal, signal_strength, rationale,
        confidence, reasoning,
        regime, regime_note,
        rsi, macd_hist, bb_pct,
        atr_dist_ma20, rsi_pct_rank, realized_vol_7d,
        suggested_target, suggested_stop,
        current_price, timestamp, config_used
    """
    df_raw = fetch_ohlcv(ticker, interval=interval, force_refresh=force_refresh)
    df = add_regime(build_features(df_raw))
    signals_df = generate_signals(df_raw, config)

    last_raw = df_raw.iloc[-1]
    last_feat = df.iloc[-1]
    last_sig = signals_df.iloc[-1]

    signal = last_sig["signal"]
    strength = int(last_sig["signal_strength"])
    regime = str(last_feat.get("regime", "choppy"))

    # Confidence: map signal_strength (0-3) to a calibrated-ish probability
    # Honest framing: 0.5 = no edge, higher = more conditions aligned
    _conf_map = {("HOLD", 0): 0.50, ("HOLD", 1): 0.52,
                 ("BUY",  2): 0.60, ("BUY",  3): 0.68,
                 ("SELL", 2): 0.60, ("SELL", 3): 0.68}
    confidence = _conf_map.get((signal, strength), 0.50)

    # Plain-English reasoning from feature values
    rsi_rank = last_feat.get("rsi_pct_rank", 0.5)
    atr_dist = last_feat.get("atr_dist_ma20", 0.0)
    rvol = last_feat.get("realized_vol_7d", 0.0)
    reasoning_parts = [
        f"RSI at {rsi_rank:.0%} of its 90d range",
        f"price {abs(atr_dist):.1f} ATRs {'above' if atr_dist > 0 else 'below'} 20d MA",
        f"7d realized vol {rvol:.0%} annualized",
    ]
    reasoning = "; ".join(reasoning_parts)

    # Suggested entry / target / stop based on ATR
    atr = float(last_feat.get("atr", 0.0))
    price = float(last_raw["close"])
    if signal == "BUY" and atr > 0:
        suggested_target = round(price + _TARGET_ATR * atr, 0)
        suggested_stop = round(price - _STOP_ATR * atr, 0)
    elif signal == "SELL" and atr > 0:
        suggested_target = round(price - _TARGET_ATR * atr, 0)
        suggested_stop = round(price + _STOP_ATR * atr, 0)
    else:
        suggested_target = None
        suggested_stop = None

    return {
        "signal": signal,
        "signal_strength": strength,
        "rationale": last_sig["rationale"],
        "confidence": confidence,
        "reasoning": reasoning,
        "regime": regime,
        "regime_note": _REGIME_NOTES.get(regime, ""),
        "rsi": round(float(last_feat.get("rsi", 0.0)), 1),
        "macd_hist": round(float(last_sig.get("macd_hist", 0.0)), 0),
        "bb_pct": round(float(last_feat.get("bb_pct", 0.5)), 3),
        "atr_dist_ma20": round(float(atr_dist), 2),
        "rsi_pct_rank": round(float(rsi_rank), 3),
        "realized_vol_7d": round(float(rvol), 3),
        "suggested_target": suggested_target,
        "suggested_stop": suggested_stop,
        "current_price": round(price, 2),
        "timestamp": signals_df.index[-1].to_pydatetime(),
        "config_used": config,
    }
