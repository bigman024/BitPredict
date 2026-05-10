"""Extended feature engineering: price + on-chain + macro → single ML-ready DataFrame."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.engineering import FEATURE_COLS, build_features
from src.features.regime import add_regime


def _rolling_zscore(s: pd.Series, window: int = 90) -> pd.Series:
    """Z-score vs. rolling window mean/std."""
    m = s.rolling(window, min_periods=window // 3).mean()
    sd = s.rolling(window, min_periods=window // 3).std()
    return (s - m) / sd.replace(0, np.nan)


def _rolling_pct_rank(s: pd.Series, window: int = 90) -> pd.Series:
    """Rolling percentile rank (0-1)."""
    return s.rolling(window, min_periods=window // 3).apply(
        lambda x: float(np.sum(x[:-1] < x[-1])) / max(len(x) - 1, 1),
        raw=True,
    )


def _engineer_series(df_out: pd.DataFrame, raw: pd.Series,
                     prefix: str, window: int = 90, change_window: int = 7) -> None:
    """Add z-score, pct_change, and pct_rank columns for a raw series in-place."""
    if raw.isna().all():
        return
    df_out[f"{prefix}_zscore"]   = _rolling_zscore(raw, window)
    df_out[f"{prefix}_7d_chg"]   = raw.pct_change(change_window)
    df_out[f"{prefix}_pct_rank"] = _rolling_pct_rank(raw, window)


def build_extended_features(
    df_price: pd.DataFrame,
    df_onchain: pd.DataFrame,
    df_macro: pd.DataFrame,
) -> pd.DataFrame:
    """Merge price + on-chain + macro and engineer all features.

    Returns a DataFrame with all price features (from build_features) plus
    engineered on-chain and macro features. Index is the price DataFrame's index
    (daily BTC OHLCV dates). On-chain/macro data aligned by date; unmatched dates
    → NaN (XGBoost handles NaN natively — no forward/backfill).
    """
    # Start with price features (includes regime_encoded from add_regime)
    df = add_regime(build_features(df_price))

    # ── On-chain features ─────────────────────────────────────────────────
    if not df_onchain.empty:
        oc_idx = df_onchain.copy()
        if oc_idx.index.tz is not None:
            oc_idx.index = oc_idx.index.tz_localize(None)
        oc = oc_idx.reindex(df.index)

        if "active_addresses" in oc.columns:
            _engineer_series(df, oc["active_addresses"], "active_addr")

        if "tx_count" in oc.columns:
            _engineer_series(df, oc["tx_count"], "tx_count")

        if "hash_rate" in oc.columns:
            _engineer_series(df, oc["hash_rate"], "hash_rate")

        if "mempool_bytes" in oc.columns:
            df["mempool_zscore"] = _rolling_zscore(oc["mempool_bytes"])

        if "net_exchange_flow" in oc.columns:
            _engineer_series(df, oc["net_exchange_flow"], "net_exch_flow")

        if "sopr" in oc.columns:
            df["sopr"] = oc["sopr"]
            df["sopr_7d_ma"] = oc["sopr"].rolling(7, min_periods=3).mean()
            df["sopr_zscore"] = _rolling_zscore(oc["sopr"])

        if "mvrv" in oc.columns:
            df["mvrv"] = oc["mvrv"]
            _engineer_series(df, oc["mvrv"], "mvrv")

        if "nvt_adj" in oc.columns:
            df["nvt_adj_zscore"] = _rolling_zscore(oc["nvt_adj"])

    # ── Macro features ────────────────────────────────────────────────────
    if not df_macro.empty:
        mac_idx = df_macro.copy()
        if mac_idx.index.tz is not None:
            mac_idx.index = mac_idx.index.tz_localize(None)
        mac = mac_idx.reindex(df.index)

        for col, prefix in [("dxy", "dxy"), ("spy", "spy"),
                             ("gld", "gld"), ("tlt", "tlt"), ("vix", "vix")]:
            if col in mac.columns:
                _engineer_series(df, mac[col], prefix)

        # ETH/BTC ratio
        if "eth_usd" in mac.columns:
            btc_close = df_price["close"].reindex(df.index)
            eth_btc = mac["eth_usd"] / btc_close.replace(0, np.nan)
            _engineer_series(df, eth_btc, "eth_btc_ratio")

        # Rolling BTC-SPY and BTC-DXY correlations
        btc_ret = df_price["close"].reindex(df.index).pct_change()
        if "spy" in mac.columns:
            spy_ret = mac["spy"].pct_change()
            df["btc_spy_corr_30d"] = btc_ret.rolling(30, min_periods=15).corr(spy_ret)
        if "dxy" in mac.columns:
            dxy_ret = mac["dxy"].pct_change()
            df["btc_dxy_corr_30d"] = btc_ret.rolling(30, min_periods=15).corr(dxy_ret)

        # Funding rates
        if "funding_rate_8h" in mac.columns:
            df["funding_rate_zscore"] = _rolling_zscore(mac["funding_rate_8h"])
        if "funding_rate_7d_ma" in mac.columns:
            df["funding_rate_7d_ma"] = mac["funding_rate_7d_ma"]

        # Stablecoin supply change
        if "stablecoin_supply_7d_chg" in mac.columns:
            sc = mac["stablecoin_supply_7d_chg"]
            df["stablecoin_supply_7d_chg"] = sc
            df["stablecoin_pct_rank"] = _rolling_pct_rank(sc)

    return df


def build_extended_feature_cols(df: pd.DataFrame) -> list[str]:
    """Return the list of extended feature columns present in df.

    Starts with the base FEATURE_COLS, appends all on-chain and macro
    engineered columns that exist in df.
    """
    _ONCHAIN_PREFIXES = [
        "active_addr_zscore", "active_addr_7d_chg", "active_addr_pct_rank",
        "tx_count_zscore", "tx_count_7d_chg", "tx_count_pct_rank",
        "hash_rate_zscore", "hash_rate_7d_chg", "hash_rate_pct_rank",
        "mempool_zscore",
        "net_exch_flow_zscore", "net_exch_flow_7d_chg", "net_exch_flow_pct_rank",
        "sopr", "sopr_7d_ma", "sopr_zscore",
        "mvrv", "mvrv_zscore", "mvrv_7d_chg", "mvrv_pct_rank",
        "nvt_adj_zscore",
    ]
    _MACRO_PREFIXES = [
        "dxy_zscore", "dxy_7d_chg", "dxy_pct_rank",
        "spy_zscore", "spy_7d_chg", "spy_pct_rank",
        "gld_zscore", "gld_7d_chg", "gld_pct_rank",
        "tlt_zscore", "tlt_7d_chg", "tlt_pct_rank",
        "vix_zscore", "vix_7d_chg", "vix_pct_rank",
        "eth_btc_ratio_zscore", "eth_btc_ratio_7d_chg", "eth_btc_ratio_pct_rank",
        "btc_spy_corr_30d", "btc_dxy_corr_30d",
        "funding_rate_zscore", "funding_rate_7d_ma",
        "stablecoin_supply_7d_chg", "stablecoin_pct_rank",
    ]
    extra = [c for c in _ONCHAIN_PREFIXES + _MACRO_PREFIXES if c in df.columns]
    return FEATURE_COLS + extra
