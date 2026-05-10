from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


def compute_stats(df: pd.DataFrame, price_col: str = "close") -> dict:
    """Compute full descriptive stats on a price series.

    Returns a dict with keys:
        mean, median, mean_median_gap_pct
        std, iqr, cv
        percentiles (dict: p1..p99)
        skewness, kurtosis, shape_label
        outlier_count, outlier_pct
        ma_7d, ma_28d, ma_200d  (last value of each moving average)
        current_price, n
    """
    s: pd.Series = df[price_col].dropna()
    n = len(s)

    mean = float(s.mean())
    median = float(s.median())
    std = float(s.std())
    iqr = float(s.quantile(0.75) - s.quantile(0.25))
    cv = std / mean if mean != 0 else float("nan")
    mean_median_gap_pct = abs(mean - median) / median * 100

    pct_levels = [1, 5, 25, 50, 75, 90, 95, 99]
    percentiles = {f"p{p}": float(s.quantile(p / 100)) for p in pct_levels}

    skewness = float(scipy_stats.skew(s))
    kurtosis = float(scipy_stats.kurtosis(s))

    if abs(skewness) < 0.5:
        shape_label = "approximately normal"
    elif skewness > 0.5:
        shape_label = "right-skewed (positive)"
    else:
        shape_label = "left-skewed (negative)"

    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr_val = q3 - q1
    outliers = s[(s < q1 - 1.5 * iqr_val) | (s > q3 + 1.5 * iqr_val)]
    outlier_count = len(outliers)
    outlier_pct = outlier_count / n * 100

    # Moving averages on the full series (requires datetime index, best-effort)
    def _last_ma(window: int) -> float | None:
        if len(s) < window:
            return None
        return float(s.rolling(window).mean().iloc[-1])

    return {
        "n": n,
        "current_price": float(s.iloc[-1]),
        "mean": mean,
        "median": median,
        "mean_median_gap_pct": mean_median_gap_pct,
        "std": std,
        "iqr": iqr,
        "cv": cv,
        "percentiles": percentiles,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "shape_label": shape_label,
        "outlier_count": outlier_count,
        "outlier_pct": outlier_pct,
        "ma_7d": _last_ma(7),
        "ma_28d": _last_ma(28),
        "ma_200d": _last_ma(200),
    }


def format_summary(s: dict) -> str:
    """Return a human-readable distribution summary string."""
    p = s["percentiles"]
    lines = [
        "=" * 60,
        f"BTC-USD  Price Distribution  (n={s['n']} periods)",
        "=" * 60,
        "",
        "Central Tendency",
        f"  Mean   : ${s['mean']:>12,.0f}",
        f"  Median : ${s['median']:>12,.0f}",
        f"  Gap    : {s['mean_median_gap_pct']:.1f}%  {'⚠ skewed — median more reliable' if s['mean_median_gap_pct'] > 10 else ''}",
        "",
        "Spread",
        f"  Std Dev: ${s['std']:>12,.0f}",
        f"  IQR    : ${s['iqr']:>12,.0f}",
        f"  CV     :  {s['cv']:.3f}  (StdDev / Mean)",
        "",
        "Percentiles",
        f"  p1  : ${p['p1']:>12,.0f}    (floor — lowest 1%)",
        f"  p5  : ${p['p5']:>12,.0f}",
        f"  p25 : ${p['p25']:>12,.0f}    (Q1)",
        f"  p50 : ${p['p50']:>12,.0f}    (median)",
        f"  p75 : ${p['p75']:>12,.0f}    (Q3)",
        f"  p90 : ${p['p90']:>12,.0f}",
        f"  p95 : ${p['p95']:>12,.0f}",
        f"  p99 : ${p['p99']:>12,.0f}    (ceiling — top 1%)",
        "",
        "Distribution Shape",
        f"  Shape    : {s['shape_label']}",
        f"  Skewness : {s['skewness']:.3f}",
        f"  Kurtosis : {s['kurtosis']:.3f}  ({'heavy tails' if s['kurtosis'] > 1 else 'light/normal tails'})",
        f"  Outliers : {s['outlier_count']} periods ({s['outlier_pct']:.1f}%)  [IQR method]",
        "",
        "Moving Averages  (current price vs MAs)",
        f"  Current : ${s['current_price']:>12,.0f}",
    ]

    for label, key in [("7d MA", "ma_7d"), ("28d MA", "ma_28d"), ("200d MA", "ma_200d")]:
        val = s[key]
        if val is not None:
            diff_pct = (s["current_price"] - val) / val * 100
            direction = "above" if diff_pct >= 0 else "below"
            lines.append(f"  {label}   : ${val:>12,.0f}  ({abs(diff_pct):.1f}% {direction})")
        else:
            lines.append(f"  {label}   : insufficient data")

    lines.append("=" * 60)
    return "\n".join(lines)
