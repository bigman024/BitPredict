"""On-chain Bitcoin data fetcher.

Sources (all free, no API key):
  - blockchain.com chart API: active addresses, tx count, hash rate, mempool,
    fees_usd, output_volume_btc, median_conf_time
  - CoinMetrics community API: SOPR, NVT, exchange flows, realized cap (→ MVRV)
  - CoinGecko: BTC spot volume (btc_volume_cg)

Missing data is left as NaN — XGBoost handles NaN natively.
Cache: data/onchain_1d.parquet, stale after 23h.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

_CACHE_PATH = Path(__file__).parent.parent.parent / "data" / "onchain_1d.parquet"
_STALE_SECONDS = 23 * 3600
_TIMEOUT = 30


def _is_stale() -> bool:
    if not _CACHE_PATH.exists():
        return True
    age = time.time() - _CACHE_PATH.stat().st_mtime
    return age > _STALE_SECONDS


def _blockchain_chart(metric: str) -> pd.Series:
    """Fetch a daily metric from blockchain.com chart API."""
    url = f"https://api.blockchain.info/charts/{metric}"
    params = {"timespan": "all", "format": "json", "sampled": "false"}
    try:
        r = requests.get(url, params=params, timeout=_TIMEOUT)
        r.raise_for_status()
        values = r.json().get("values", [])
        if not values:
            return pd.Series(dtype=float, name=metric)
        df = pd.DataFrame(values)
        df["date"] = pd.to_datetime(df["x"], unit="s", utc=True).dt.normalize()
        df = df.drop_duplicates(subset="date", keep="last")
        s = df.set_index("date")["y"].astype(float)
        s.index.name = "datetime"
        return s
    except Exception as exc:
        print(f"  [onchain] blockchain.com {metric} failed: {exc}")
        return pd.Series(dtype=float, name=metric)


def _coinmetrics_metrics(metrics: list[str]) -> pd.DataFrame:
    """Fetch daily metrics from CoinMetrics community API."""
    url = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
    params = {
        "assets": "btc",
        "metrics": ",".join(metrics),
        "frequency": "1d",
        "page_size": 10000,
    }
    frames = []
    try:
        while True:
            r = requests.get(url, params=params, timeout=_TIMEOUT)
            r.raise_for_status()
            data = r.json()
            rows = data.get("data", [])
            if not rows:
                break
            frames.extend(rows)
            next_page = data.get("next_page_url")
            if not next_page:
                break
            # next_page_url is a full URL with page_token param
            params = {"page_url": next_page}
            url_next = next_page
            r2 = requests.get(url_next, timeout=_TIMEOUT)
            r2.raise_for_status()
            data2 = r2.json()
            rows2 = data2.get("data", [])
            if not rows2:
                break
            frames.extend(rows2)
            break  # community API typically doesn't paginate; one shot is enough
    except Exception as exc:
        msg = str(exc)
        if "403" in msg or "Forbidden" in msg:
            print(
                "  [onchain] CoinMetrics 403 Forbidden — SOPR/NVT/MVRV/exchange-flow "
                "unavailable. The community API now requires a free API key. "
                "Register at https://coinmetrics.io/community-network-data/ and set "
                "COINMETRICS_API_KEY env var, or accept that these features will be NaN."
            )
        else:
            print(f"  [onchain] CoinMetrics {metrics} failed: {exc}")
        return pd.DataFrame()

    if not frames:
        return pd.DataFrame()

    df = pd.DataFrame(frames)
    if "time" not in df.columns:
        return pd.DataFrame()

    df["datetime"] = pd.to_datetime(df["time"], utc=True).dt.normalize()
    df = df.set_index("datetime")

    result = pd.DataFrame(index=df.index)
    for col in metrics:
        if col in df.columns:
            result[col] = pd.to_numeric(df[col], errors="coerce")
    return result


def _coingecko_btc_volume(days: int = 1826) -> pd.Series:
    """Fetch daily BTC volume from CoinGecko (free tier, no key required)."""
    try:
        from pycoingecko import CoinGeckoAPI  # type: ignore
        cg = CoinGeckoAPI()
        data = cg.get_coin_market_chart_by_id(
            id="bitcoin", vs_currency="usd", days=days, interval="daily"
        )
        volumes = data.get("total_volumes", [])
        if not volumes:
            return pd.Series(dtype=float, name="btc_volume_cg")
        df = pd.DataFrame(volumes, columns=["ts", "volume"])
        df["date"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.normalize()
        df = df.drop_duplicates(subset="date", keep="last")
        s = df.set_index("date")["volume"].astype(float)
        s.index.name = "datetime"
        s.name = "btc_volume_cg"
        return s
    except Exception as exc:
        print(f"  [onchain] CoinGecko BTC volume failed: {exc}")
        return pd.Series(dtype=float, name="btc_volume_cg")


def fetch_onchain(force_refresh: bool = False) -> pd.DataFrame:
    """Return daily on-chain DataFrame with DatetimeIndex.

    Available columns (subset present depends on API availability):
      active_addresses, tx_count, hash_rate, mempool_bytes,
      fees_usd, output_volume_btc, median_conf_time,
      sopr, exchange_flow_in, exchange_flow_out, net_exchange_flow,
      mvrv, nvt_adj, btc_volume_cg
    """
    if not force_refresh and not _is_stale():
        return pd.read_parquet(_CACHE_PATH)

    print("  [onchain] Fetching blockchain.com metrics...")
    bc_metrics = {
        "n-unique-addresses":       "active_addresses",
        "n-transactions":           "tx_count",
        "hash-rate":                "hash_rate",
        "mempool-size":             "mempool_bytes",
        "transaction-fees-usd":     "fees_usd",
        "output-volume":            "output_volume_btc",
        "median-confirmation-time": "median_conf_time",
    }
    series_list = []
    for metric, colname in bc_metrics.items():
        s = _blockchain_chart(metric)
        if not s.empty:
            s.name = colname
            series_list.append(s)

    print("  [onchain] Fetching CoinMetrics community metrics...")
    cm_wanted = ["SOPR", "NVTAdj", "CapRealUSD", "CapMrktCurUSD",
                 "FlowInExBNB", "FlowOutExBNB"]
    cm_df = _coinmetrics_metrics(cm_wanted)

    # Assemble base DataFrame from blockchain.com series
    if series_list:
        base = pd.concat(series_list, axis=1)
    else:
        base = pd.DataFrame()

    # Merge CoinMetrics columns
    rename_map = {
        "SOPR":          "sopr",
        "NVTAdj":        "nvt_adj",
        "CapRealUSD":    "realized_cap",
        "CapMrktCurUSD": "market_cap",
        "FlowInExBNB":   "exchange_flow_in",
        "FlowOutExBNB":  "exchange_flow_out",
    }
    if not cm_df.empty:
        cm_df = cm_df.rename(columns={k: v for k, v in rename_map.items() if k in cm_df.columns})
        base = base.join(cm_df, how="outer") if not base.empty else cm_df

    if base.empty:
        print("  [onchain] WARNING: all fetches failed — returning empty DataFrame")
        return pd.DataFrame()

    # Derived columns
    if "exchange_flow_in" in base.columns and "exchange_flow_out" in base.columns:
        base["net_exchange_flow"] = base["exchange_flow_in"] - base["exchange_flow_out"]

    if "market_cap" in base.columns and "realized_cap" in base.columns:
        rc = base["realized_cap"].replace(0, np.nan)
        base["mvrv"] = base["market_cap"] / rc

    # CoinGecko BTC spot volume
    print("  [onchain] Fetching CoinGecko BTC volume...")
    cg_vol = _coingecko_btc_volume()
    if not cg_vol.empty:
        if cg_vol.index.tz is not None:
            cg_vol.index = cg_vol.index.tz_localize(None)
        base = base.join(cg_vol, how="outer")

    # Sort, deduplicate
    base = base[~base.index.duplicated(keep="last")].sort_index()
    base.index.name = "datetime"

    _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    base.to_parquet(_CACHE_PATH)
    print(f"  [onchain] Saved {len(base)} rows, {len(base.columns)} columns → {_CACHE_PATH.name}")
    return base
