from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

from .binance import fetch_binance_ohlcv
from .cache import get_cached, is_stale, save_cache

_RESAMPLE_OHLCV = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
}

# Ticker mapping: generic → Binance symbol
_BINANCE_SYMBOL: dict[str, str] = {
    "BTC-USD": "BTCUSDT",
    "ETH-USD": "ETHUSDT",
}

# Period string → days of history (None = full history from 2017)
_PERIOD_DAYS: dict[str, int | None] = {
    "1y": 365,
    "2y": 730,
    "5y": 1826,
    "max": None,
}

_BINANCE_LAUNCH = "2019-09-23"  # Binance.US launch date


def _period_to_start(period: str) -> str:
    days = _PERIOD_DAYS.get(period)
    if days is None:
        return _BINANCE_LAUNCH
    start = datetime.utcnow() - timedelta(days=days)
    return start.strftime("%Y-%m-%d")


def _fetch_binance(ticker: str, interval: str, period: str) -> pd.DataFrame:
    symbol = _BINANCE_SYMBOL.get(ticker, ticker.replace("-", ""))
    start_date = _period_to_start(period)
    return fetch_binance_ohlcv(symbol=symbol, interval=interval, start_date=start_date)


def _fetch_yfinance_fallback(ticker: str, interval: str, period: str) -> pd.DataFrame:
    """yfinance fallback — capped at ~2y by the provider."""
    yf_intervals = {"1h": "1h", "4h": "1h", "1d": "1d"}
    raw = yf.download(ticker, period=period, interval=yf_intervals[interval],
                      progress=False, auto_adjust=True)
    if raw.empty:
        raise ValueError(f"yfinance returned no data for {ticker}")
    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.columns = ["open", "high", "low", "close", "volume"]
    df.index.name = "datetime"
    if interval == "4h":
        df = df.resample("4h").agg(_RESAMPLE_OHLCV).dropna()
    return df


def fetch_ohlcv(
    ticker: str = "BTC-USD",
    interval: str = "1d",
    period: str = "max",
    source: str = "binance",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetch OHLCV data, returning cached copy when fresh.

    Args:
        ticker:        Asset ticker (e.g. "BTC-USD")
        interval:      "1h" | "4h" | "1d"
        period:        History period: "1y" | "2y" | "5y" | "max"
                       "max" fetches full Binance history from 2017-08-17
        source:        "binance" (default) | "yfinance"
        force_refresh: Skip cache and re-fetch

    Returns:
        DataFrame with DatetimeIndex("datetime"), columns [open, high, low, close, volume]
    """
    if interval not in ("1h", "4h", "1d"):
        raise ValueError(f"interval must be '1h', '4h', or '1d', got '{interval}'")

    # For Binance "max" fetches use a special cache key so "2y" and "max" don't collide
    cache_interval = interval if period != "max" else f"{interval}_full"

    if not force_refresh and not is_stale(ticker, cache_interval):
        cached = get_cached(ticker, cache_interval)
        if cached is not None:
            # Slice to requested period if a shorter period is requested from full cache
            if period != "max" and period in _PERIOD_DAYS and _PERIOD_DAYS[period]:
                cutoff = datetime.utcnow() - timedelta(days=_PERIOD_DAYS[period])
                cached = cached[cached.index >= pd.Timestamp(cutoff)]
            return cached

    if source == "binance":
        df = _fetch_binance(ticker, interval, period)
    elif source == "yfinance":
        df = _fetch_yfinance_fallback(ticker, interval, period)
    else:
        raise ValueError(f"source must be 'binance' or 'yfinance', got '{source}'")

    save_cache(ticker, cache_interval, df)
    return df
