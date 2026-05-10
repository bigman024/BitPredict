"""Binance public klines API — no API key required, full history from 2017-08-17."""

from __future__ import annotations

import time
from datetime import datetime, timezone

import pandas as pd
import requests

_BASE_URL = "https://api.binance.us/api/v3/klines"  # US endpoint, no geo-block
_LIMIT = 1000  # max bars per request
_BINANCE_LAUNCH = "2019-09-23"  # Binance.US BTCUSDT launch date

_INTERVAL_MAP = {"1h": "1h", "4h": "4h", "1d": "1d"}


def _to_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def _from_ms(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).replace(tzinfo=None)


def fetch_binance_ohlcv(
    symbol: str = "BTCUSDT",
    interval: str = "1d",
    start_date: str = _BINANCE_LAUNCH,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Fetch full OHLCV history from Binance public klines endpoint.

    Args:
        symbol:     Binance trading pair (e.g. "BTCUSDT")
        interval:   "1h" | "4h" | "1d"
        start_date: ISO date string "YYYY-MM-DD", earliest = 2017-08-17
        end_date:   ISO date string or None (= today)

    Returns:
        DataFrame with DatetimeIndex named "datetime",
        columns [open, high, low, close, volume] as float64.
    """
    if interval not in _INTERVAL_MAP:
        raise ValueError(f"interval must be one of {list(_INTERVAL_MAP)}, got '{interval}'")

    start_dt = datetime.fromisoformat(start_date)
    end_dt = datetime.fromisoformat(end_date) if end_date else datetime.utcnow()

    cursor = _to_ms(start_dt)
    end_ms = _to_ms(end_dt)

    all_rows: list[list] = []

    while cursor < end_ms:
        params = {
            "symbol": symbol,
            "interval": _INTERVAL_MAP[interval],
            "startTime": cursor,
            "endTime": end_ms,
            "limit": _LIMIT,
        }
        resp = requests.get(_BASE_URL, params=params, timeout=10)
        resp.raise_for_status()
        rows = resp.json()

        if not rows:
            break

        all_rows.extend(rows)
        # next page starts after the last close_time
        cursor = rows[-1][6] + 1

        if len(rows) < _LIMIT:
            break

        time.sleep(0.05)  # gentle pacing — well within rate limits

    if not all_rows:
        raise ValueError(f"Binance returned no data for {symbol} {interval} from {start_date}")

    df = pd.DataFrame(all_rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "n_trades", "taker_buy_base",
        "taker_buy_quote", "ignore",
    ])

    df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.tz_localize(None)
    df = df.set_index("datetime")
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    df.index.name = "datetime"
    df = df.sort_index()

    # Drop any duplicate timestamps (rare but possible at pagination boundary)
    df = df[~df.index.duplicated(keep="last")]

    return df
