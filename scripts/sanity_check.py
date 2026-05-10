"""Sanity check: fetch 2y daily BTC data, run stats, print distribution summary + interpretation."""

import sys
from pathlib import Path

# Allow running as a standalone script from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.fetcher import fetch_ohlcv
from src.stats.descriptive import compute_stats, format_summary


def _interpret(s: dict) -> str:
    p = s["percentiles"]
    lines = ["Interpretation", "-" * 40]

    # Shape and skew
    skew = s["skewness"]
    if abs(skew) < 0.5:
        lines.append(
            f"Shape: The 2-year daily close distribution is {s['shape_label']} "
            f"(skewness={skew:.2f}). Mean (${s['mean']:,.0f}) and median "
            f"(${s['median']:,.0f}) are close — neither is systematically misleading."
        )
    elif skew > 0:
        lines.append(
            f"Shape: Right-skewed (skewness={skew:.2f}). A small number of high-price "
            f"periods pull the mean (${s['mean']:,.0f}) above the median "
            f"(${s['median']:,.0f}). Use the median as your baseline price reference."
        )
    else:
        lines.append(
            f"Shape: Left-skewed (skewness={skew:.2f}). Low-price tail is longer. "
            f"Median (${s['median']:,.0f}) is more representative than mean (${s['mean']:,.0f})."
        )

    # Spread
    lines.append(
        f"Spread: CV={s['cv']:.2f} means price varies ±{s['cv']*100:.0f}% on average "
        f"relative to the mean — BTC is a high-volatility asset. The middle 50% of "
        f"daily closes ranged ${p['p25']:,.0f}–${p['p75']:,.0f} (IQR ${s['iqr']:,.0f})."
    )

    # Outliers
    if s["outlier_count"] == 0:
        lines.append(
            "Outliers: No IQR outliers detected — price moves have been continuous "
            "without extreme single-day gaps in this period."
        )
    else:
        lines.append(
            f"Outliers: {s['outlier_count']} periods ({s['outlier_pct']:.1f}%) flagged "
            f"as outliers by IQR method. Investigate these dates before using them as signals."
        )

    # Notable percentiles
    lines.append(
        f"Range context: The lowest 1% of closes sat at ${p['p1']:,.0f}; "
        f"the top 1% reached ${p['p99']:,.0f}. "
        f"Current price (${s['current_price']:,.0f}) sits "
        f"{'above the median' if s['current_price'] > p['p50'] else 'below the median'} "
        f"and {'above' if s['current_price'] > s['ma_200d'] else 'below'} the 200d MA."
    )

    # MA context
    if s["ma_200d"] is not None:
        above_200 = s["current_price"] > s["ma_200d"]
        lines.append(
            f"Trend: Price is {'above' if above_200 else 'below'} the 200d MA "
            f"(${s['ma_200d']:,.0f}), a common bull/bear dividing line. "
            f"The 7d MA (${s['ma_7d']:,.0f}) is "
            f"{'above' if s['ma_7d'] > s['ma_28d'] else 'below'} the 28d MA — "
            f"short-term momentum is {'positive' if s['ma_7d'] > s['ma_28d'] else 'negative'}."
        )

    return "\n".join(lines)


def main() -> None:
    print("Fetching 2y daily BTC-USD data...")
    df = fetch_ohlcv("BTC-USD", interval="1d", period="2y")
    print(f"Retrieved {len(df)} daily closes  ({df.index[0].date()} → {df.index[-1].date()})\n")

    s = compute_stats(df)
    print(format_summary(s))
    print()
    print(_interpret(s))


if __name__ == "__main__":
    main()
