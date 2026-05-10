from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .indicators import add_indicators

# Module-level defaults (used when no params passed — backward-compatible)
RSI_BUY_THRESHOLD = 35
RSI_SELL_THRESHOLD = 65
BB_BUY_PCT = 0.2
BB_SELL_PCT = 0.8
MIN_CONFLUENCE = 2


@dataclass
class StrategyParams:
    """All tunable parameters for the confluence signal strategy."""
    rsi_period: int = 14
    rsi_buy: int = RSI_BUY_THRESHOLD
    rsi_sell: int = RSI_SELL_THRESHOLD
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal_period: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    bb_buy_pct: float = BB_BUY_PCT
    bb_sell_pct: float = BB_SELL_PCT
    min_confluence: int = MIN_CONFLUENCE


def generate_signals(
    df: pd.DataFrame,
    params: StrategyParams | None = None,
) -> pd.DataFrame:
    """Compute confluence buy/sell signals from RSI, MACD, and Bollinger Bands.

    Args:
        df:     OHLCV DataFrame
        params: StrategyParams instance. Uses module defaults when None.

    Returns copy of df (with indicators) plus columns:
        signal          'BUY' | 'SELL' | 'HOLD'
        signal_strength  int 0-3
        rationale        str listing which conditions fired
    """
    p = params or StrategyParams()

    out = add_indicators(
        df,
        rsi_period=p.rsi_period,
        macd_fast=p.macd_fast,
        macd_slow=p.macd_slow,
        macd_signal_period=p.macd_signal_period,
        bb_period=p.bb_period,
        bb_std=p.bb_std,
    )

    hist = out["macd_hist"]
    prev_hist = hist.shift(1)
    macd_bull_cross = (np.sign(hist) > np.sign(prev_hist)) & (np.sign(hist) > 0)
    macd_bear_cross = (np.sign(hist) < np.sign(prev_hist)) & (np.sign(hist) < 0)

    buy_rsi = out["rsi"] < p.rsi_buy
    buy_macd = macd_bull_cross
    buy_bb = out["bb_pct"] < p.bb_buy_pct

    sell_rsi = out["rsi"] > p.rsi_sell
    sell_macd = macd_bear_cross
    sell_bb = out["bb_pct"] > p.bb_sell_pct

    buy_strength = buy_rsi.astype(int) + buy_macd.astype(int) + buy_bb.astype(int)
    sell_strength = sell_rsi.astype(int) + sell_macd.astype(int) + sell_bb.astype(int)

    signals, strengths, rationales = [], [], []

    for i in range(len(out)):
        bs = int(buy_strength.iloc[i])
        ss = int(sell_strength.iloc[i])

        if bs >= p.min_confluence and bs >= ss:
            sig = "BUY"
            strength = bs
            parts = []
            if buy_rsi.iloc[i]:
                parts.append(f"RSI={out['rsi'].iloc[i]:.0f}<{p.rsi_buy}")
            if buy_macd.iloc[i]:
                parts.append("MACD bullish cross")
            if buy_bb.iloc[i]:
                parts.append(f"BB%={out['bb_pct'].iloc[i]:.2f}<{p.bb_buy_pct}")
        elif ss >= p.min_confluence and ss > bs:
            sig = "SELL"
            strength = ss
            parts = []
            if sell_rsi.iloc[i]:
                parts.append(f"RSI={out['rsi'].iloc[i]:.0f}>{p.rsi_sell}")
            if sell_macd.iloc[i]:
                parts.append("MACD bearish cross")
            if sell_bb.iloc[i]:
                parts.append(f"BB%={out['bb_pct'].iloc[i]:.2f}>{p.bb_sell_pct}")
        else:
            sig = "HOLD"
            strength = max(bs, ss)
            parts = []

        signals.append(sig)
        strengths.append(strength)
        rationales.append(", ".join(parts) if parts else "—")

    out["signal"] = signals
    out["signal_strength"] = strengths
    out["rationale"] = rationales

    return out
