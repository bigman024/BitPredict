"""Phase 3 Step 1 checkpoint: fetch full Binance history, show splits and updated baseline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.backtest.engine import run_backtest
from src.ingestion.fetcher import fetch_ohlcv
from src.signals.generator import StrategyParams, generate_signals
from src.tuning.splits import print_split_summary, split_data

FEE = 0.001
CAPITAL = 10_000.0
BASELINE = StrategyParams()  # Phase 2 defaults


def _rough_regime(split, name):
    """Print fraction of bars where close > 200d MA (bull proxy)."""
    if len(split) < 200:
        print(f"  {name}: too short for 200d MA")
        return
    ma200 = split["close"].rolling(200).mean()
    above = (split["close"] > ma200).sum()
    pct = above / len(split) * 100
    print(f"  {name}: {pct:.0f}% bars above 200d MA ({'bull-dominant' if pct > 55 else 'bear-dominant' if pct < 45 else 'mixed'})")


def _backtest_summary(split, name, params):
    sdf = generate_signals(split, params)
    r = run_backtest(sdf, initial_capital=CAPITAL, fee_pct=FEE)
    m = r["metrics"]
    swing = "✓" if 3 <= m["avg_hold_days"] <= 21 else "✗"
    print(
        f"  {name:<8} ret={m['total_return_pct']:+6.1f}%  BH={m['buy_hold_return_pct']:+6.1f}%  "
        f"α={m['alpha']:+6.1f}%  sharpe={m['sharpe_ratio']:+.3f}  "
        f"hold={m['avg_hold_days']:.0f}d{swing}  trades/mo={m['trades_per_month']:.1f}"
    )


def main():
    print("=" * 70)
    print("Phase 3 — Step 1: Data Source Verification")
    print("=" * 70)

    # ── Daily data ────────────────────────────────────────────────────────
    print("\n[1/3] Fetching full daily BTC history from Binance...")
    df_1d = fetch_ohlcv("BTC-USD", interval="1d", period="max", source="binance")
    print(f"  Daily bars : {len(df_1d)}")
    print(f"  Date range : {df_1d.index[0].date()} → {df_1d.index[-1].date()}")
    print(f"  Years      : {(df_1d.index[-1] - df_1d.index[0]).days / 365:.1f}")
    print(f"  Price range: ${df_1d['close'].min():,.0f} → ${df_1d['close'].max():,.0f}")

    # ── 4h data ───────────────────────────────────────────────────────────
    print("\n  Fetching 4h data (Binance native, no resample)...")
    df_4h = fetch_ohlcv("BTC-USD", interval="4h", period="max", source="binance")
    print(f"  4h bars    : {len(df_4h)}")
    print(f"  Date range : {df_4h.index[0].date()} → {df_4h.index[-1].date()}")

    # ── Train/val/test splits on daily ────────────────────────────────────
    print("\n[2/3] Train / Val / Test splits on daily data (60/20/20):")
    train, val, test = split_data(df_1d, train_frac=0.60, val_frac=0.20)
    print_split_summary(train, val, test)

    print("\n  Regime distribution (% bars above 200d MA = bull proxy):")
    _rough_regime(train, "Train")
    _rough_regime(val, "Val  ")
    _rough_regime(test, "Test ")

    # ── Baseline on expanded data ──────────────────────────────────────────
    print("\n[3/3] Phase 2 baseline strategy on expanded data (updated ceiling):")
    for name, split in [("Train", train), ("Val", val), ("Test", test)]:
        _backtest_summary(split, name, BASELINE)

    print("\n" + "=" * 70)
    print("Step 1 complete. Review splits and baseline before proceeding to Step 2.")
    print("=" * 70)


if __name__ == "__main__":
    main()
