"""Phase 3 Step 3: regime detection + regime-segmented backtest on validation set."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from src.backtest.engine import run_backtest
from src.features.engineering import build_features
from src.features.regime import add_regime, regime_distribution
from src.ingestion.fetcher import fetch_ohlcv
from src.signals.generator import StrategyParams, generate_signals
from src.tuning.splits import split_data

FEE = 0.001
CAPITAL = 10_000.0
BASELINE = StrategyParams()


def _run(df, params=None):
    sdf = generate_signals(df, params)
    return run_backtest(sdf, initial_capital=CAPITAL, fee_pct=FEE)


def main():
    print("=" * 70)
    print("Phase 3 — Step 3: Regime Detection + Segmented Backtest")
    print("=" * 70)

    df_raw = fetch_ohlcv("BTC-USD", interval="1d", period="max", source="binance")
    df = add_regime(build_features(df_raw))
    train, val, test = split_data(df_raw)

    # Reindex regime labels onto the raw splits
    train_r = df.loc[train.index]
    val_r = df.loc[val.index]

    # ── Regime distributions ──────────────────────────────────────────────
    print("\n[1/3] Regime distribution per split:")
    for name, split in [("Train", train_r), ("Val", val_r), ("Test", df.loc[test.index])]:
        dist = regime_distribution(split)
        parts = "  ".join(f"{k}={v:.0%}" for k, v in dist.items())
        print(f"  {name:<6}: {parts}")

    # ── Regime-segmented validation backtest ──────────────────────────────
    print("\n[2/3] Baseline strategy performance by regime on validation set:")
    print(f"  {'Regime':<12} {'n_trades':>8} {'win_rate':>9} {'avg_hold':>9} {'sharpe':>8} {'return':>8}")

    # Run backtest on full validation set to get trades with dates
    val_signals = generate_signals(val_r, BASELINE)
    val_result = run_backtest(val_signals, initial_capital=CAPITAL, fee_pct=FEE)

    # Tag each trade with its entry-bar regime
    regime_trades: dict[str, list] = {"trend_up": [], "trend_down": [], "choppy": [], "high_vol": []}
    for trade in val_result["trades"]:
        entry = trade["entry_date"]
        if entry in val_r.index:
            reg = val_r.loc[entry, "regime"]
        else:
            reg = "choppy"
        regime_trades[reg].append(trade)

    for regime, trades in regime_trades.items():
        if not trades:
            print(f"  {regime:<12} {'0':>8}")
            continue
        n = len(trades)
        winners = sum(1 for t in trades if t["pnl_usd"] > 0)
        win_rate = winners / n * 100
        avg_hold = np.mean([t["hold_days"] for t in trades])
        pnls = [t["pnl_pct"] for t in trades]
        avg_ret = np.mean(pnls)
        # Approximate Sharpe from trade returns
        std_ret = np.std(pnls) if len(pnls) > 1 else 1.0
        sharpe_approx = avg_ret / std_ret * np.sqrt(12) if std_ret > 0 else 0  # monthly
        print(
            f"  {regime:<12} {n:>8} {win_rate:>8.0f}%  {avg_hold:>8.1f}d  "
            f"{sharpe_approx:>7.2f}  {avg_ret:>+7.1f}%"
        )

    # ── Regime-filtered strategy ───────────────────────────────────────────
    print("\n[3/3] Regime-filtered strategy (only trade in 'choppy' regime):")
    # Mask: HOLD signal if not in choppy regime
    filtered_signals = val_signals.copy()
    non_choppy = val_r["regime"] != "choppy"
    filtered_signals.loc[non_choppy, "signal"] = "HOLD"

    filt_result = run_backtest(filtered_signals, initial_capital=CAPITAL, fee_pct=FEE)
    fm = filt_result["metrics"]
    unfiltered_m = val_result["metrics"]

    print(f"\n  {'':20} {'Unfiltered':>12} {'Choppy-only':>12}")
    for label, uk, fk in [
        ("Total return %",    "total_return_pct",    "total_return_pct"),
        ("B&H return %",      "buy_hold_return_pct", "buy_hold_return_pct"),
        ("Alpha %",           "alpha",               "alpha"),
        ("Sharpe",            "sharpe_ratio",        "sharpe_ratio"),
        ("Trades",            "n_trades",            "n_trades"),
        ("Avg hold days",     "avg_hold_days",       "avg_hold_days"),
        ("Win rate %",        "win_rate",            "win_rate"),
    ]:
        uv = unfiltered_m.get(uk, 0)
        fv = fm.get(fk, 0)
        print(f"  {label:<20} {uv:>12.1f} {fv:>12.1f}")

    print("\n" + "=" * 70)
    regime_sharpe = {
        regime: (np.mean([t["pnl_pct"] for t in trades]) / max(np.std([t["pnl_pct"] for t in trades]), 0.01) * np.sqrt(12)
                 if trades else 0.0)
        for regime, trades in regime_trades.items()
    }
    best_regime = max(regime_sharpe, key=regime_sharpe.get)
    best_sharpe = regime_sharpe[best_regime]
    if best_sharpe > 0.5:
        print(f"Decision: '{best_regime}' regime shows Sharpe {best_sharpe:.2f} > 0.5.")
        print("  → Regime filter is potentially useful. Test on test set in ML pipeline.")
    else:
        print(f"Decision: No regime shows Sharpe > 0.5 (best: '{best_regime}' at {best_sharpe:.2f}).")
        print("  → Regime filter alone doesn't rescue the baseline. Proceed to ML layer.")
    print("=" * 70)


if __name__ == "__main__":
    main()
