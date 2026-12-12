"""Binance BTCUSDT daily order flow fetcher — taker buy/sell volume and CVD.

CVD (Cumulative Volume Delta) = running sum of (taker_buy_volume - taker_sell_volume).
Rising CVD = aggressive buying dominant. Falling CVD = aggressive selling dominant.

Source: Binance public klines API (no key required).
Cache: data/orderflow_1d.parquet, stale after 23h.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

_CACHE_PATH = Path(__file__).parent.parent.parent / "data" / "orderflow_1d.parquet"
_STALE_SECONDS = 23 * 3600
_BASE_URL = "https://api.binance.us/api/v3/klines"
_BINANCE_START = "2019-09-23"
_TIMEOUT = 10
_LIMIT = 1000


def _is_stale() -> bool:
    if not _CACHE_PATH.exists():
        return True
    return (time.time() - _CACHE_PATH.stat().st_mtime) > _STALE_SECONDS


def _fetch_klines(symbol: str, start_date: str) -> list[list]:
    """Paginate Binance 1d klines from start_date to now. Returns raw rows."""
    start_ts = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    cursor = int(start_ts.timestamp() * 1000)
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    all_rows: list[list] = []

    while cursor < end_ms:
        params = {
            "symbol": symbol,
            "interval": "1d",
            "startTime": cursor,
            "endTime": end_ms,
            "limit": _LIMIT,
        }
        # 3-retry exponential backoff
        rows = None
        for attempt in range(3):
            try:
                r = requests.get(_BASE_URL, params=params, timeout=_TIMEOUT)
                r.raise_for_status()
                rows = r.json()
                break
            except Exception as exc:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

        if not rows:
            break
        all_rows.extend(rows)
        cursor = rows[-1][6] + 1  # close_time + 1ms to avoid duplicates
        if len(rows) < _LIMIT:
            break
        time.sleep(0.05)  # rate-limit pacing

    return all_rows


def fetch_cvd_daily(
    symbol: str = "BTCUSDT",
    years: int = 6,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Return daily order flow DataFrame with DatetimeIndex.

    Columns:
        total_volume       — total BTC traded that day
        taker_buy_volume   — BTC bought by takers (aggressive buyers)
        taker_sell_volume  — BTC sold by takers (= total - taker_buy)
        delta              — taker_buy_volume - taker_sell_volume
        cvd                — cumulative delta from series start
    """
    if not force_refresh and not _is_stale():
        return pd.read_parquet(_CACHE_PATH)

    print(f"  [orderflow] Fetching Binance {symbol} daily klines from {_BINANCE_START}...")
    try:
        raw_rows = _fetch_klines(symbol, _BINANCE_START)
    except Exception as exc:
        print(f"  [orderflow] Fetch failed: {exc}")
        return pd.DataFrame()

    if not raw_rows:
        print("  [orderflow] No data returned.")
        return pd.DataFrame()

    records = []
    for row in raw_rows:
        # Binance kline fields (0-indexed):
        # 0=openTime 1=open 2=high 3=low 4=close 5=volume 6=closeTime
        # 7=quoteAssetVolume 8=numberOfTrades 9=takerBuyBaseAssetVolume
        # 10=takerBuyQuoteAssetVolume 11=ignore
        open_time_ms = int(row[0])
        total_vol = float(row[5])
        taker_buy = float(row[9])
        taker_sell = total_vol - taker_buy
        delta = taker_buy - taker_sell
        dt = pd.to_datetime(open_time_ms, unit="ms", utc=True).normalize()
        records.append({
            "datetime": dt,
            "total_volume": total_vol,
            "taker_buy_volume": taker_buy,
            "taker_sell_volume": taker_sell,
            "delta": delta,
        })

    df = pd.DataFrame(records)
    df["datetime"] = df["datetime"].dt.tz_localize(None)
    df = df.set_index("datetime")
    df = df[~df.index.duplicated(keep="last")].sort_index()

    # CVD is a running cumulative total from series start — never windowed
    df["cvd"] = df["delta"].cumsum()

    _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_CACHE_PATH)
    print(f"  [orderflow] Saved {len(df)} rows → {_CACHE_PATH.name}")
    return df
