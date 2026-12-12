"""Export a static snapshot of BitPredict's output for the web showcase (web/data.json).

Runs the same pipeline as app/worker.py (signal, historical analogs, recommendation,
macro/on-chain context) plus a price history and a backtest, then writes plain JSON
that web/index.html renders. Netlify can't run Python, so the page shows this snapshot.

Usage:  python scripts/export_web_snapshot.py
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "web" / "data.json"


def _clean(o):
    """Recursively convert numpy/pandas values to JSON-safe Python values."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.strftime("%Y-%m-%d")
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    return str(o)


def main() -> None:
    from app.worker import _build_context_snapshot
    from src.analogs.matcher import find_analogs
    from src.backtest.engine import run_backtest
    from src.context.recommender import make_recommendation
    from src.data.macro import fetch_macro
    from src.data.onchain import fetch_onchain
    from src.features.engineering import FEATURE_COLS, build_features
    from src.features.regime import add_regime
    from src.ingestion.fetcher import fetch_ohlcv
    from src.signals.generator import generate_signals
    from src.strategy import TUNED_CONFIG, get_current_signal

    sig = get_current_signal(interval="1d")
    sig.pop("config_used", None)
    raw = fetch_ohlcv(interval="1d")
    df = add_regime(build_features(raw))
    cols = [c for c in FEATURE_COLS if c in df.columns]
    analogs = find_analogs(df, cols, n_analogs=20, outcome_horizons=[7, 14, 21])
    rec = make_recommendation(sig, analogs, horizon=14)

    try:
        ctx = _build_context_snapshot(fetch_onchain(), fetch_macro(), raw)
    except Exception as exc:  # context is optional on the page
        print(f"context skipped: {exc}")
        ctx = {}

    signals_df = generate_signals(raw, TUNED_CONFIG)
    bt = run_backtest(signals_df)
    eq = bt["equity_curve"]
    eq = eq.iloc[:: max(1, len(eq) // 400)]
    bh = raw["close"].reindex(eq.index)
    bh = bh / bh.iloc[0] * 10_000.0

    hist = raw["close"].iloc[-365:]
    analog_rows = analogs.reset_index().to_dict(orient="records")

    snapshot = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "signal": sig,
        "recommendation": rec,
        "analogs": analog_rows,
        "context": ctx,
        "price_history": [{"date": d, "close": c} for d, c in hist.items()],
        "backtest": {
            "metrics": bt["metrics"],
            "n_trades": len(bt["trades"]),
            "equity": [{"date": d, "strategy": s, "buy_hold": h}
                       for d, s, h in zip(eq.index, eq.values, bh.values)],
        },
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(_clean(snapshot), indent=1))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB); signal={sig['signal']} verdict={rec['verdict']}")


if __name__ == "__main__":
    main()
