"""Step 1: Analog date histogram across all BUY signals in the test set."""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.analogs.matcher import find_analogs
from src.features.engineering import FEATURE_COLS, build_features
from src.features.regime import add_regime
from src.ingestion.fetcher import fetch_ohlcv
from src.signals.generator import generate_signals
from src.tuning.splits import split_data


def main():
    print("Fetching OHLCV data...")
    df_raw = fetch_ohlcv("BTC-USD", interval="1d")

    print("Building features and regime...")
    df_feat = add_regime(build_features(df_raw))

    print("Generating signals...")
    df_sig = generate_signals(df_raw)

    _, _, df_test_raw = split_data(df_raw)
    test_start = df_test_raw.index[0]

    buy_dates = df_sig[(df_sig.index >= test_start) & (df_sig["signal"] == "BUY")].index.tolist()
    print(f"\nTest set starts: {test_start.date()}")
    print(f"BUY signals in test set: {len(buy_dates)}")

    year_counts: dict[int, int] = defaultdict(int)
    n_signals_with_analogs = 0
    total_analogs = 0

    for signal_date in buy_dates:
        query_pos = df_feat.index.get_loc(signal_date)
        df_hist = df_feat.iloc[: query_pos + 1]

        analogs = find_analogs(
            df_hist,
            feature_cols=FEATURE_COLS,
            n_analogs=20,
            require_same_regime=True,
        )
        if analogs.empty:
            print(f"  {signal_date.date()} — no analogs returned (skipped)")
            continue

        n_signals_with_analogs += 1
        for _, row in analogs.iterrows():
            yr = row["analog_date"].year
            year_counts[yr] += 1
            total_analogs += 1

    print("\n=== Analog Date Histogram (all BUY signals, test set) ===")
    for yr in sorted(year_counts):
        pct = year_counts[yr] / total_analogs * 100 if total_analogs else 0
        bar = "#" * int(pct / 2)
        print(f"  {yr}: {year_counts[yr]:4d}  ({pct:5.1f}%)  {bar}")

    print(f"\nTotal: {total_analogs} analogs across {n_signals_with_analogs} BUY signals")

    pre2024 = sum(v for k, v in year_counts.items() if k < 2024)
    post2024 = sum(v for k, v in year_counts.items() if k >= 2024)
    print(f"Pre-2024:  {pre2024} ({pre2024/total_analogs*100:.1f}%)")
    print(f"2024+:     {post2024} ({post2024/total_analogs*100:.1f}%)")


if __name__ == "__main__":
    main()
