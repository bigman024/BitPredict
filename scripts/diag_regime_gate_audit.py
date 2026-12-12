"""Step 2a: How many candidates does the regime gate eliminate per year?"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features.engineering import FEATURE_COLS, build_features
from src.features.regime import add_regime
from src.ingestion.fetcher import fetch_ohlcv
from src.signals.generator import generate_signals
from src.tuning.splits import split_data


def _year_dist(dates) -> dict[int, int]:
    counts: dict[int, int] = defaultdict(int)
    for d in dates:
        counts[d.year] += 1
    return dict(counts)


def main():
    print("Fetching and building features...")
    df_raw = fetch_ohlcv("BTC-USD", interval="1d")
    df_feat = add_regime(build_features(df_raw))
    df_sig = generate_signals(df_raw)

    _, _, df_test_raw = split_data(df_raw)
    test_start = df_test_raw.index[0]

    buy_dates = df_sig[(df_sig.index >= test_start) & (df_sig["signal"] == "BUY")].index.tolist()
    print(f"Test set start: {test_start.date()}  |  BUY signals: {len(buy_dates)}\n")

    lookback_days = 30
    min_time_gap_days = 180

    total_before: dict[int, int] = defaultdict(int)
    total_after: dict[int, int] = defaultdict(int)

    for signal_date in buy_dates:
        query_pos = df_feat.index.get_loc(signal_date)
        query_start = max(0, query_pos - lookback_days + 1)
        gap_cutoff = df_feat.index[max(0, query_pos - min_time_gap_days)]

        # Query regime (modal over lookback window)
        query_regimes = df_feat["regime"].iloc[query_start : query_pos + 1]
        current_regime = query_regimes.mode().iloc[0] if not query_regimes.empty else None

        # All candidates before the gap
        candidates = df_feat[df_feat.index < gap_cutoff]

        before_dist = _year_dist(candidates.index)
        after_regime = candidates[candidates["regime"] == current_regime] if current_regime else candidates
        after_dist = _year_dist(after_regime.index)

        for yr, cnt in before_dist.items():
            total_before[yr] += cnt
        for yr, cnt in after_dist.items():
            total_after[yr] += cnt

        print(f"  {signal_date.date()}  regime={current_regime}  "
              f"candidates_before={len(candidates)}  after_gate={len(after_regime)}")

    print("\n=== Regime Gate Survivorship by Year (summed over all BUY signals) ===")
    print(f"{'Year':>6}  {'Before':>8}  {'After':>8}  {'Survival%':>10}")
    for yr in sorted(set(total_before) | set(total_after)):
        before = total_before.get(yr, 0)
        after = total_after.get(yr, 0)
        pct = after / before * 100 if before else 0
        print(f"  {yr}    {before:8d}   {after:8d}   {pct:8.1f}%")

    total_b = sum(total_before.values())
    total_a = sum(total_after.values())
    print(f"\n  Total   {total_b:8d}   {total_a:8d}   {total_a/total_b*100:.1f}%")

    pre2024_b = sum(v for k, v in total_before.items() if k < 2024)
    pre2024_a = sum(v for k, v in total_after.items() if k < 2024)
    post2024_b = sum(v for k, v in total_before.items() if k >= 2024)
    post2024_a = sum(v for k, v in total_after.items() if k >= 2024)

    print(f"\n  Pre-2024 survival:  {pre2024_a}/{pre2024_b} = {pre2024_a/pre2024_b*100:.1f}%" if pre2024_b else "  Pre-2024: no data")
    print(f"  2024+  survival:    {post2024_a}/{post2024_b} = {post2024_a/post2024_b*100:.1f}%" if post2024_b else "  2024+: no data")


if __name__ == "__main__":
    main()
