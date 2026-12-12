"""On-chain accumulation/distribution signal calibration.

Rigorously tests whether the on-chain accumulation score has genuine predictive
edge for BTC daily direction. Follows the same methodology as phase55_calibration.py.

Splits:
  Train:      2019-09-01 → 2022-07-01
  Validation: 2022-07-01 → 2023-12-01
  Test:       2023-12-01 → 2026-05-13

Pipeline:
  1. Fetch price + on-chain data
  2. Build normalized accumulation features
  3. Grid-search weights/thresholds on TRAIN ONLY
  4. Evaluate on val + test (frozen params — no peeking)
  5. Forced-diversity counterfactual on test set
  6. Print verdict block

Verdict criteria:
  (a) Edge confirmed: test accuracy ≥ 58%, p < 0.05, diversity gap ≤ 10pp
  (b) Marginal edge:  test accuracy 52–58% OR p 0.05–0.15 OR gap 10–15pp
  (c) No edge:        below 52% OR p > 0.15 OR gap > 15pp

DO NOT change the app's NEUTRAL mode unless verdict is (a) and user approves.
"""

import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src.backtest.engine import run_backtest
from src.data.onchain import fetch_onchain
from src.ingestion.fetcher import fetch_ohlcv
from src.signals.onchain_signal import OnchainParams, generate_onchain_signals
from src.tuning.metrics import swing_metrics

# ── Constants ──────────────────────────────────────────────────────────────────

TRAIN_START = "2019-09-01"
TRAIN_END   = "2022-07-01"
VAL_START   = "2022-07-01"
VAL_END     = "2023-12-01"
TEST_START  = "2023-12-01"
TEST_END    = "2026-05-13"

HORIZON_DAYS   = 14        # primary evaluation horizon
TARGET_PCT     = 0.05      # placeholder — optimized on train
STOP_PCT       = -0.03     # placeholder — optimized on train
TIME_STOP_DAYS = 14        # placeholder — optimized on train
FEE            = 0.001
CAPITAL        = 10_000.0


# ── Utilities ──────────────────────────────────────────────────────────────────

def _split(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    mask = (df.index >= start) & (df.index < end)
    return df[mask]


def _pval(n_up: int, n: int) -> float:
    if n == 0:
        return float("nan")
    return binomtest(n_up, n, p=0.5, alternative="two-sided").pvalue


def forward_base_rate(close: pd.Series, horizon: int = 14) -> dict:
    """Base rate of close.pct_change(horizon) > 0 over a price series.

    Proper null for win-rate comparison. A signal whose win rate matches
    the base rate has no edge — it's just riding the drift.
    """
    fwd_returns = close.pct_change(horizon).shift(-horizon)
    valid = fwd_returns.dropna()
    if len(valid) == 0:
        return {"base_rate": float("nan"), "n_periods": 0, "mean_fwd_return": float("nan")}
    return {
        "base_rate": float((valid > 0).mean()),
        "n_periods": int(len(valid)),
        "mean_fwd_return": float(valid.mean()),
    }


def _evaluate_signals(
    df_signals: pd.DataFrame,
    raw: pd.DataFrame,
    horizon: int = HORIZON_DAYS,
) -> dict:
    """Measure accuracy, p-value, and signal stats for a set of signals.

    Win = price higher than entry after `horizon` trading days.
    """
    buy_dates = df_signals[df_signals["signal"] == "BUY"].index
    results = []
    for dt in buy_dates:
        loc = raw.index.get_loc(dt)
        if loc + horizon >= len(raw):
            continue
        entry = raw["close"].iloc[loc]
        exit_ = raw["close"].iloc[loc + horizon]
        ret = (exit_ - entry) / entry
        results.append({
            "date": dt,
            "ret": ret,
            "up": 1 if ret > 0 else 0,
            "year": dt.year,
        })

    if not results:
        return {
            "n": 0, "n_up": 0, "accuracy": float("nan"),
            "p_value": float("nan"), "avg_win": float("nan"),
            "avg_loss": float("nan"), "expectancy": float("nan"),
            "by_year": {}, "trade_details": [],
        }

    rdf = pd.DataFrame(results)
    n = len(rdf)
    n_up = int(rdf["up"].sum())
    wins = rdf[rdf["up"] == 1]["ret"]
    losses = rdf[rdf["up"] == 0]["ret"]

    avg_win  = float(wins.mean())  if not wins.empty  else float("nan")
    avg_loss = float(losses.mean()) if not losses.empty else float("nan")
    win_rate = n_up / n
    expectancy = (win_rate * avg_win + (1 - win_rate) * avg_loss) if n > 0 else float("nan")

    by_year = rdf.groupby("year")["up"].agg(["sum", "count"]).to_dict("index")

    return {
        "n": n,
        "n_up": n_up,
        "accuracy": win_rate,
        "p_value": _pval(n_up, n),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "expectancy": expectancy,
        "by_year": by_year,
        "trade_details": results,
    }


def _run_backtest_for_signals(df_signals: pd.DataFrame) -> dict:
    result = run_backtest(
        df_signals,
        initial_capital=CAPITAL,
        fee_pct=FEE,
        stop_loss_pct=abs(STOP_PCT),
        profit_target_pct=TARGET_PCT,
        max_hold_days=TIME_STOP_DAYS,
    )
    return swing_metrics(result, "", FEE)


# ── Optimization (train set only) ──────────────────────────────────────────────

def _optimize_params(
    df_price_train: pd.DataFrame,
    df_onchain: pd.DataFrame,
    weight_overrides: dict | None = None,
) -> OnchainParams:
    """Grid search over weights and thresholds on the training set only.

    weight_overrides: dict of OnchainParams field names to force to a fixed value
    (e.g. {"w_nvt": 0.0} when NVT data is unavailable). Overridden weights are
    excluded from the grid search and held constant at 0.
    """
    overrides = weight_overrides or {}
    print("\n[optimize] Grid-searching params on training set...")
    if overrides:
        print(f"[optimize] Zeroing weights for missing data: {list(overrides.keys())}")

    # Search space: vary top-3 weights and both thresholds
    active_addr_30d_vals = [0.15, 0.20, 0.25]
    tx_vol_vals          = [0.15, 0.20, 0.25]
    nvt_vals             = [-0.20, -0.15, -0.10]
    buy_thresh_vals      = [1.0, 1.5, 2.0, 2.5]

    best_sharpe = -np.inf
    best_params = OnchainParams()
    n_combos = len(active_addr_30d_vals) * len(tx_vol_vals) * len(nvt_vals) * len(buy_thresh_vals)
    print(f"[optimize] {n_combos} combinations...")

    for i, (aa30, tv, nvt, bt) in enumerate(
        product(active_addr_30d_vals, tx_vol_vals, nvt_vals, buy_thresh_vals)
    ):
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{n_combos}...", end="\r")

        params = OnchainParams(
            w_active_addr_30d=aa30,
            w_tx_volume_price=tv,
            w_nvt=overrides.get("w_nvt", nvt),
            w_price_vol_div=overrides.get("w_price_vol_div", 0.10),
            buy_threshold=bt,
            sell_threshold=-bt,
        )
        try:
            df_sig = generate_onchain_signals(df_price_train, df_onchain, params)
            if df_sig["signal"].eq("BUY").sum() < 3:
                continue
            sm = _run_backtest_for_signals(df_sig)
            sharpe = sm.get("sharpe_ratio", -np.inf)
            if not np.isfinite(sharpe):
                continue
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_params = params
        except Exception:
            continue

    print(f"\n[optimize] Best train Sharpe: {best_sharpe:.3f}")
    print(f"[optimize] Best params: "
          f"aa30={best_params.w_active_addr_30d}, "
          f"tv={best_params.w_tx_volume_price}, "
          f"nvt={best_params.w_nvt}, "
          f"threshold=±{best_params.buy_threshold}")
    return best_params


# ── Forced-diversity counterfactual ────────────────────────────────────────────

def _forced_diversity_accuracy(
    df_signals: pd.DataFrame,
    raw: pd.DataFrame,
    horizon: int = HORIZON_DAYS,
    seed: int = 42,
) -> tuple[float, dict]:
    """Resample BUY signals to equal count per year, measure accuracy.

    Returns (accuracy, by_year_counts).
    """
    buy_dates = df_signals[df_signals["signal"] == "BUY"].index
    if len(buy_dates) == 0:
        return float("nan"), {}

    year_groups: dict[int, list] = {}
    for dt in buy_dates:
        loc = raw.index.get_loc(dt)
        if loc + horizon >= len(raw):
            continue
        year_groups.setdefault(dt.year, []).append(dt)

    if len(year_groups) < 2:
        return float("nan"), {}

    min_count = min(len(v) for v in year_groups.values())
    if min_count == 0:
        return float("nan"), {}

    rng = np.random.default_rng(seed)
    sampled_dates = []
    by_year_counts = {}
    for year, dates in sorted(year_groups.items()):
        chosen = rng.choice(dates, size=min_count, replace=False).tolist()
        sampled_dates.extend(chosen)
        by_year_counts[year] = min_count

    results = []
    for dt in sampled_dates:
        loc = raw.index.get_loc(dt)
        if loc + horizon >= len(raw):
            continue
        entry = raw["close"].iloc[loc]
        exit_ = raw["close"].iloc[loc + horizon]
        results.append(1 if exit_ > entry else 0)

    if not results:
        return float("nan"), by_year_counts

    return float(np.mean(results)), by_year_counts


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("ON-CHAIN ACCUMULATION SIGNAL CALIBRATION")
    print("=" * 55)

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\nFetching price data (Binance daily)...")
    raw = fetch_ohlcv("BTC-USD", interval="1d", period="max", source="binance")
    raw.index = pd.to_datetime(raw.index).tz_localize(None)

    print("Fetching on-chain data (force refresh to include new columns)...")
    df_onchain = fetch_onchain(force_refresh=True)
    if df_onchain.index.tz is not None:
        df_onchain.index = df_onchain.index.tz_localize(None)

    # ── Split price data ──────────────────────────────────────────────────────
    train_raw = _split(raw, TRAIN_START, TRAIN_END)
    val_raw   = _split(raw, VAL_START,   VAL_END)
    test_raw  = _split(raw, TEST_START,  TEST_END)

    for name, split in [("train", train_raw), ("val", val_raw), ("test", test_raw)]:
        if split.empty:
            print(f"  WARNING: {name} split is empty!")
            continue
        btc_ret = split["close"].iloc[-1] / split["close"].iloc[0] - 1
        print(f"  {name}: {split.index[0].date()} → {split.index[-1].date()}  "
              f"n={len(split)}  BTC={btc_ret:+.0%}")

    # ── Pre-flight: verify data quality before wasting time on grid search ────
    required_columns = [
        "active_addresses", "fees_usd", "hash_rate", "mempool_bytes",
        "tx_count", "output_volume_btc",
    ]
    optional_columns = ["nvt_adj", "btc_volume_cg", "sopr", "mvrv"]

    missing_required = [
        c for c in required_columns
        if c not in df_onchain.columns or df_onchain[c].notna().sum() < 100
    ]
    missing_optional = [
        c for c in optional_columns
        if c not in df_onchain.columns or df_onchain[c].notna().sum() < 100
    ]

    if missing_required:
        print(f"\nABORT: Required columns missing or mostly-NaN: {missing_required}")
        print("Fix data fetcher before running calibration.")
        return "c"

    if missing_optional:
        print(f"\nWARN: Optional columns unavailable, weights will be zeroed: {missing_optional}")

    # Zero out weights for optional columns that have no data
    default_overrides: dict = {}
    if "nvt_adj" in missing_optional:
        default_overrides["w_nvt"] = 0.0
    if "btc_volume_cg" in missing_optional:
        default_overrides["w_price_vol_div"] = 0.0

    # ── Optimize on training set only ────────────────────────────────────────
    optimized = _optimize_params(train_raw, df_onchain, weight_overrides=default_overrides)

    # ── Generate signals for all splits with frozen optimized params ──────────
    print("\nGenerating signals for all splits (frozen optimized params)...")

    results = {}
    for name, split in [("train", train_raw), ("val", val_raw), ("test", test_raw)]:
        if split.empty:
            results[name] = {"n": 0, "n_up": 0, "accuracy": float("nan"),
                             "p_value": float("nan"), "avg_win": float("nan"),
                             "avg_loss": float("nan"), "by_year": {},
                             "base_rate": float("nan"), "mean_fwd_return": float("nan")}
            continue
        df_sig = generate_onchain_signals(split, df_onchain, optimized)
        r = _evaluate_signals(df_sig, split)
        base = forward_base_rate(split["close"], horizon=HORIZON_DAYS)
        r["base_rate"] = base["base_rate"]
        r["mean_fwd_return"] = base["mean_fwd_return"]
        results[name] = r
        n_buy = df_sig["signal"].eq("BUY").sum()
        print(f"  [{name}] {n_buy} BUY signals out of {len(split)} bars")

    # ── Forced-diversity counterfactual (test set) ────────────────────────────
    test_sig = generate_onchain_signals(test_raw, df_onchain, optimized)
    div_acc, div_by_year = _forced_diversity_accuracy(test_sig, test_raw)
    natural_acc = results["test"]["accuracy"]
    gap = (natural_acc - div_acc) * 100 if (
        np.isfinite(natural_acc) and np.isfinite(div_acc)
    ) else float("nan")

    # ── Feature importances (by absolute contribution to score) ───────────────
    importances = [
        ("active_addresses_zscore_30d",     abs(optimized.w_active_addr_30d)),
        ("active_addresses_zscore_365d",    abs(optimized.w_active_addr_365d)),
        ("tx_volume_to_price_ratio_zscore", abs(optimized.w_tx_volume_price)),
        ("nvt_ratio_zscore",                abs(optimized.w_nvt)),
        ("hash_rate_change_30d",            abs(optimized.w_hash_rate)),
        ("price_to_volume_divergence_30d",  abs(optimized.w_price_vol_div)),
        ("tx_velocity_zscore",              abs(optimized.w_tx_velocity)),
    ]
    importances.sort(key=lambda x: x[1], reverse=True)

    # ── Signal date distribution in test set ──────────────────────────────────
    test_by_year = results["test"].get("by_year", {})

    # ── Verdict block ─────────────────────────────────────────────────────────
    print()
    print("=" * 55)
    print("ON-CHAIN ACCUMULATION SIGNAL CALIBRATION")
    print("=" * 55)

    for name in ["train", "val", "test"]:
        r = results[name]
        n         = r["n"]
        acc       = r["accuracy"]
        pval_50   = r["p_value"]
        base_rate = r.get("base_rate", float("nan"))
        fwd_ret   = r.get("mean_fwd_return", float("nan"))
        acc_str   = f"{acc:.1%}"       if np.isfinite(acc)       else "N/A"
        pval_str  = f"{pval_50:.3f}"   if np.isfinite(pval_50)   else "N/A"
        base_str  = f"{base_rate:.1%}" if np.isfinite(base_rate) else "N/A"
        edge_pp   = (acc - base_rate) * 100 if (np.isfinite(acc) and np.isfinite(base_rate)) else float("nan")
        edge_str  = f"{edge_pp:+.1f}pp" if np.isfinite(edge_pp) else "N/A"
        fwd_str   = f"{fwd_ret:+.2%}"  if np.isfinite(fwd_ret)  else "N/A"
        print(f"{name.capitalize()} set:     {acc_str} accuracy, {n} signals, p={pval_str} (vs 50%)")
        print(f"  Baseline 14d fwd>0:     {base_str}  mean_fwd={fwd_str}")
        print(f"  Edge over baseline:     {edge_str}")

    div_acc_str = f"{div_acc:.1%}" if np.isfinite(div_acc) else "N/A"
    gap_str = f"{gap:.1f}" if np.isfinite(gap) else "N/A"
    print(f"Forced diversity: {div_acc_str} accuracy on test set")
    print(f"Gap:              {gap_str} percentage points")

    print()
    print("Feature importances (weight magnitude):")
    for feat, weight in importances[:5]:
        print(f"  - {feat}: {weight:.2f}")

    print()
    print("Signal date distribution (test set, by year):")
    for year, info in sorted(test_by_year.items()):
        n_year = info.get("count", info.get("sum", 0) + (info.get("count", 0) - info.get("sum", 0)))
        # by_year stores {"sum": n_up, "count": n_total}
        count = info["count"] if "count" in info else 0
        print(f"  {year}: {count} signals")

    # ── Determine verdict ─────────────────────────────────────────────────────
    test_acc     = results["test"]["accuracy"]
    test_pval_50 = results["test"]["p_value"]
    test_base    = results["test"].get("base_rate", 0.5)
    test_n       = results["test"]["n"]
    test_n_up    = results["test"]["n_up"]
    gap_val      = gap if np.isfinite(gap) else 100.0

    # p-value vs actual base rate (the honest null)
    if test_n > 0 and np.isfinite(test_base):
        p_vs_baseline = binomtest(
            k=test_n_up, n=test_n, p=test_base, alternative="greater"
        ).pvalue
    else:
        p_vs_baseline = float("nan")

    edge_pp = (test_acc - test_base) * 100 if (
        np.isfinite(test_acc) and np.isfinite(test_base)
    ) else float("nan")
    forced_diversity_passes = gap_val <= 10.0

    print()
    base_str_ = f"{test_base:.1%}" if np.isfinite(test_base) else "N/A"
    pvb_str   = f"{p_vs_baseline:.4f}" if np.isfinite(p_vs_baseline) else "N/A"
    print(f"  p-value vs baseline ({base_str_}): {pvb_str}")
    pval50_str = f"{test_pval_50:.3f}" if np.isfinite(test_pval_50) else "N/A"
    print(f"  (p vs 50%={pval50_str} -- misleading in a trending window, not used for verdict)")

    if (np.isfinite(edge_pp) and edge_pp >= 5.0 and
            np.isfinite(p_vs_baseline) and p_vs_baseline < 0.05 and
            forced_diversity_passes):
        verdict = "a"
        print("VERDICT: (a) Edge confirmed")
        print(f"  Edge over baseline: {edge_pp:+.1f}pp, p_vs_baseline={pvb_str}, gap={gap_val:.1f}pp.")
        print("  -> Present proposed UI/code changes and wait for approval before merging.")

    elif (np.isfinite(edge_pp) and edge_pp >= 2.0 and
              (not np.isfinite(p_vs_baseline) or p_vs_baseline <= 0.15) and
              gap_val <= 15.0):
        verdict = "b"
        print("VERDICT: (b) Marginal edge")
        print(f"  Edge={edge_pp:+.1f}pp, p_vs_baseline={pvb_str}, gap={gap_val:.1f}pp.")
        print("  -> Keep NEUTRAL mode. Surface accumulation score as informational context")
        print("    with clear disclaimer (exploratory, not trade-worthy).")

    else:
        verdict = "c"
        edge_str_ = f"{edge_pp:+.1f}pp" if np.isfinite(edge_pp) else "N/A"
        print("VERDICT: (c) No edge")
        print(f"  Edge={edge_str_}, p_vs_baseline={pvb_str}, gap={gap_val:.1f}pp.")
        print("  -> Do not add signal. Document in docs/experiments/onchain_signal_failed.md.")

    print("=" * 55)
    return verdict


if __name__ == "__main__":
    main()
