"""On-chain accumulation/distribution feature engineering.

All features are normalized (z-score or ratio) — never raw values — to avoid
the cross-epoch scale bias that killed the ATR-based analog matcher in May 2026.

Main entry point:
    build_onchain_features(df_price, df_onchain) -> pd.DataFrame

The returned DataFrame has the same DatetimeIndex as df_price, with NaN for
dates where rolling windows aren't yet full (min_periods = window // 3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _zscore(s: pd.Series, window: int) -> pd.Series:
    m = s.rolling(window, min_periods=window // 3).mean()
    sd = s.rolling(window, min_periods=window // 3).std()
    return (s - m) / sd.replace(0, np.nan)


def _rolling_corr(a: pd.Series, b: pd.Series, window: int = 30) -> pd.Series:
    return a.rolling(window, min_periods=window // 3).corr(b)


def build_onchain_features(
    df_price: pd.DataFrame,
    df_onchain: pd.DataFrame,
) -> pd.DataFrame:
    """Engineer accumulation/distribution features from price + on-chain data.

    Args:
        df_price:   Daily OHLCV DataFrame (must have 'close' and 'volume').
        df_onchain: Output of fetch_onchain() — daily on-chain metrics.

    Returns:
        DataFrame with DatetimeIndex matching df_price.index, containing the
        following normalized features (NaN for early rows):

        active_addresses_zscore_30d   - z-score of active_addresses, 30d window
        active_addresses_zscore_365d  - z-score of active_addresses, 365d window
        tx_volume_to_price_ratio_zscore - z-score of fees_usd/close, 90d
        nvt_ratio_zscore              - z-score of nvt_adj, 90d (low = undervalued)
        hash_rate_change_30d          - 30d pct_change of hash_rate
        mempool_pressure_zscore       - z-score of mempool_bytes, 90d
        tx_velocity_zscore            - z-score of output_volume_btc/21e6, 90d
        fees_zscore_30d               - z-score of fees_usd, 30d
        price_to_volume_divergence_30d - rolling 30d corr(price_ret, vol_ret)
        addresses_per_transaction_30d - rolling 30d mean of addr/tx_count
    """
    out = pd.DataFrame(index=df_price.index)

    if df_onchain.empty:
        return out

    # Align on-chain index to price index (no forward-fill — NaN is honest)
    oc = df_onchain.copy()
    if oc.index.tz is not None:
        oc.index = oc.index.tz_localize(None)
    oc = oc.reindex(df_price.index)

    close = df_price["close"]

    # ── Active address momentum ───────────────────────────────────────────────
    if "active_addresses" in oc.columns:
        aa = oc["active_addresses"]
        out["active_addresses_zscore_30d"]  = _zscore(aa, 30)
        out["active_addresses_zscore_365d"] = _zscore(aa, 365)

    # ── On-chain value / price ratio (network usage relative to price) ────────
    if "fees_usd" in oc.columns:
        fees_per_price = oc["fees_usd"] / close.replace(0, np.nan)
        out["tx_volume_to_price_ratio_zscore"] = _zscore(fees_per_price, 90)
        out["fees_zscore_30d"] = _zscore(oc["fees_usd"], 30)

    # ── NVT: low = network undervalued relative to usage = accumulation context
    if "nvt_adj" in oc.columns:
        out["nvt_ratio_zscore"] = _zscore(oc["nvt_adj"], 90)

    # ── Hash rate commitment (miners locking in capital = bullish signal) ─────
    if "hash_rate" in oc.columns:
        out["hash_rate_change_30d"] = oc["hash_rate"].pct_change(30)

    # ── Mempool pressure (urgency of transactions) ────────────────────────────
    if "mempool_bytes" in oc.columns:
        out["mempool_pressure_zscore"] = _zscore(oc["mempool_bytes"], 90)

    # ── Transaction velocity (coins changing hands rapidly = distribution) ────
    if "output_volume_btc" in oc.columns:
        velocity = oc["output_volume_btc"] / 21e6
        out["tx_velocity_zscore"] = _zscore(velocity, 90)

    # ── Price / volume correlation (divergence signals potential reversal) ────
    price_ret = close.pct_change()
    if "btc_volume_cg" in oc.columns:
        vol_ret = oc["btc_volume_cg"].pct_change()
        out["price_to_volume_divergence_30d"] = _rolling_corr(price_ret, vol_ret, 30)
    elif "volume" in df_price.columns:
        # Fall back to exchange volume if CoinGecko not available
        vol_ret = df_price["volume"].pct_change()
        out["price_to_volume_divergence_30d"] = _rolling_corr(price_ret, vol_ret, 30)

    # ── Addresses per transaction (proxy: many small users vs whale activity) ─
    if "active_addresses" in oc.columns and "tx_count" in oc.columns:
        ratio = oc["active_addresses"] / oc["tx_count"].replace(0, np.nan)
        out["addresses_per_transaction_30d"] = ratio.rolling(30, min_periods=10).mean()

    return out
