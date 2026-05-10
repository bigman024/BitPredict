"""Macro / cross-asset data fetcher.

Sources (all free):
  - yfinance: DXY, SPY, GLD, TLT, VIX, ETH-USD
  - Binance futures public API: BTC perpetual funding rates
  - CoinGecko free tier: USDT + USDC market caps (stablecoin supply)

Cache: data/macro_1d.parquet, stale after 23h.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

_CACHE_PATH = Path(__file__).parent.parent.parent / "data" / "macro_1d.parquet"
_STALE_SECONDS = 23 * 3600
_TIMEOUT = 30

_YF_TICKERS = {
    "dxy": "DX-Y.NYB",
    "spy": "SPY",
    "gld": "GLD",
    "tlt": "TLT",
    "vix": "^VIX",
    "eth_usd": "ETH-USD",
}


def _is_stale() -> bool:
    if not _CACHE_PATH.exists():
        return True
    age = time.time() - _CACHE_PATH.stat().st_mtime
    return age > _STALE_SECONDS


def _fetch_yfinance() -> pd.DataFrame:
    """Fetch daily close prices for macro tickers via yfinance."""
    frames = {}
    for col, ticker in _YF_TICKERS.items():
        try:
            raw = yf.download(ticker, period="max", progress=False, auto_adjust=True)
            if raw.empty:
                continue
            # Handle MultiIndex columns from yfinance
            if isinstance(raw.columns, pd.MultiIndex):
                close = raw["Close"][ticker] if ticker in raw["Close"].columns else raw["Close"].iloc[:, 0]
            else:
                close = raw["Close"]
            close = close.squeeze()
            close.index = pd.to_datetime(close.index, utc=True).normalize()
            close.index.name = "datetime"
            frames[col] = close.astype(float)
        except Exception as exc:
            print(f"  [macro] yfinance {ticker} failed: {exc}")
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1)


def _fetch_funding_rates() -> pd.Series:
    """Fetch BTC perpetual funding rates from Binance futures (8h interval → daily mean)."""
    url = "https://fapi.binance.com/fapi/v1/fundingRate"
    all_rows = []
    params = {"symbol": "BTCUSDT", "limit": 1000}
    try:
        for _ in range(20):  # max 20 pages
            r = requests.get(url, params=params, timeout=_TIMEOUT)
            r.raise_for_status()
            rows = r.json()
            if not rows:
                break
            all_rows.extend(rows)
            # page backward: endTime = earliest timestamp - 1ms
            earliest = min(int(row["fundingTime"]) for row in rows)
            params = {"symbol": "BTCUSDT", "limit": 1000, "endTime": earliest - 1}
            if len(rows) < 1000:
                break
    except Exception as exc:
        print(f"  [macro] Binance funding rate failed: {exc}")
        return pd.Series(dtype=float, name="funding_rate_8h")

    if not all_rows:
        return pd.Series(dtype=float, name="funding_rate_8h")

    df = pd.DataFrame(all_rows)
    df["datetime"] = pd.to_datetime(df["fundingTime"].astype(int), unit="ms", utc=True).dt.normalize()
    df["fundingRate"] = pd.to_numeric(df["fundingRate"], errors="coerce")
    daily = df.groupby("datetime")["fundingRate"].mean()
    daily.name = "funding_rate_8h"
    daily.index.name = "datetime"
    return daily


def _fetch_stablecoin(coin_id: str) -> pd.Series:
    """Fetch daily market cap from CoinGecko free API."""
    url = f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart"
    params = {"vs_currency": "usd", "days": "max", "interval": "daily"}
    try:
        r = requests.get(url, params=params, timeout=_TIMEOUT)
        r.raise_for_status()
        data = r.json()
        caps = data.get("market_caps", [])
        if not caps:
            return pd.Series(dtype=float)
        df = pd.DataFrame(caps, columns=["ts_ms", "market_cap"])
        df["datetime"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True).dt.normalize()
        s = df.set_index("datetime")["market_cap"].astype(float)
        s.name = coin_id.replace("-", "_")
        s.index.name = "datetime"
        return s
    except Exception as exc:
        print(f"  [macro] CoinGecko {coin_id} failed: {exc}")
        return pd.Series(dtype=float)


def fetch_macro(force_refresh: bool = False) -> pd.DataFrame:
    """Return daily macro DataFrame with DatetimeIndex.

    Available columns (subset depends on API availability):
      dxy, spy, gld, tlt, vix, eth_usd,
      eth_btc_ratio, btc_spy_corr_30d, btc_dxy_corr_30d,
      funding_rate_8h, funding_rate_7d_ma,
      usdt_supply, usdc_supply, stablecoin_supply_7d_chg
    """
    if not force_refresh and not _is_stale():
        return pd.read_parquet(_CACHE_PATH)

    print("  [macro] Fetching yfinance cross-asset data...")
    yf_df = _fetch_yfinance()

    print("  [macro] Fetching Binance funding rates...")
    funding = _fetch_funding_rates()

    print("  [macro] Fetching CoinGecko stablecoin supply...")
    usdt = _fetch_stablecoin("tether")
    usdc = _fetch_stablecoin("usd-coin")

    # Assemble
    frames = [yf_df] if not yf_df.empty else []
    if not funding.empty:
        frames.append(funding.to_frame())

    stablecoin_parts = []
    if not usdt.empty:
        usdt.name = "usdt_supply"
        stablecoin_parts.append(usdt)
    if not usdc.empty:
        usdc.name = "usdc_supply"
        stablecoin_parts.append(usdc)
    if stablecoin_parts:
        frames.append(pd.concat(stablecoin_parts, axis=1))

    if not frames:
        print("  [macro] WARNING: all fetches failed — returning empty DataFrame")
        return pd.DataFrame()

    df = frames[0]
    for f in frames[1:]:
        df = df.join(f, how="outer")

    # Derived features (only if raw columns available)
    if "eth_usd" in df.columns:
        # ETH/BTC ratio requires BTC price — fetch from cache or compute later in extended.py
        # We'll add btc_close here if it's in the frame; otherwise skip for now
        pass

    if "funding_rate_8h" in df.columns:
        df["funding_rate_7d_ma"] = df["funding_rate_8h"].rolling(7, min_periods=3).mean()

    if "usdt_supply" in df.columns and "usdc_supply" in df.columns:
        sc_total = df["usdt_supply"].fillna(0) + df["usdc_supply"].fillna(0)
        df["stablecoin_supply_7d_chg"] = sc_total.pct_change(7)

    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index.name = "datetime"

    _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_CACHE_PATH)
    print(f"  [macro] Saved {len(df)} rows, {len(df.columns)} columns → {_CACHE_PATH.name}")
    return df
