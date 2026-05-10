import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

_CACHE_DIR = Path(os.getenv("BTC_CACHE_DIR", "./data"))

_STALE_SECONDS = {
    "1h": 50 * 60,
    "4h": 3 * 60 * 60,
    "1d": 23 * 60 * 60,
}


def _cache_path(ticker: str, interval: str) -> Path:
    safe = ticker.replace("-", "_").replace("/", "_")
    return _CACHE_DIR / f"{safe}_{interval}.parquet"


def is_stale(ticker: str, interval: str) -> bool:
    path = _cache_path(ticker, interval)
    if not path.exists():
        return True
    age = time.time() - path.stat().st_mtime
    return age > _STALE_SECONDS.get(interval, 23 * 60 * 60)


def get_cached(ticker: str, interval: str) -> pd.DataFrame | None:
    path = _cache_path(ticker, interval)
    if not path.exists():
        return None
    return pd.read_parquet(path)


def save_cache(ticker: str, interval: str, df: pd.DataFrame) -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_cache_path(ticker, interval))
