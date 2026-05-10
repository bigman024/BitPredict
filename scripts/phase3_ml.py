"""Phase 3 ML pipeline: train → calibrate → evaluate → verdict."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from src.features.engineering import FEATURE_COLS, build_features
from src.features.regime import add_regime
from src.ingestion.fetcher import fetch_ohlcv
from src.ml.calibrator import calibrate_model
from src.ml.evaluator import evaluate_ml, print_evaluation
from src.ml.trainer import TARGET_DAYS, train_model
from src.tuning.splits import print_split_summary, split_data

FEE = 0.001
CAPITAL = 10_000.0


def main():
    print("=" * 70)
    print("Phase 3 — ML Prediction Pipeline")
    print("=" * 70)

    # ── Data ──────────────────────────────────────────────────────────────
    print("\n[1/5] Preparing data...")
    raw = fetch_ohlcv("BTC-USD", interval="1d", period="max", source="binance")
    df = add_regime(build_features(raw))
    train_raw, val_raw, test_raw = split_data(raw)
    train = df.loc[train_raw.index]
    val = df.loc[val_raw.index]
    test = df.loc[test_raw.index]
    print_split_summary(train, val, test)

    # Filter feature_cols to those actually present
    feature_cols = [c for c in FEATURE_COLS if c in df.columns]
    print(f"  Features: {len(feature_cols)}  Target: price up in {TARGET_DAYS}d")

    # ── Train ─────────────────────────────────────────────────────────────
    print("\n[2/5] Training LightGBM with TimeSeriesSplit (5 folds, gap=7)...")
    model, cv_metrics = train_model(train, feature_cols, n_splits=5, verbose=True)
    print(f"  Best CV AUC: {cv_metrics['best_cv_auc']:.4f}")

    # ── Calibrate ─────────────────────────────────────────────────────────
    print("\n[3/5] Calibrating probabilities on validation set...")
    calibrated = calibrate_model(model, val, feature_cols, TARGET_DAYS)
    print("  Isotonic calibration applied.")

    # ── Evaluate on val (pre-test sanity check) ───────────────────────────
    print("\n[4/5] Evaluation on validation set (sanity check):")
    val_ev = evaluate_ml(
        calibrated, val, feature_cols, TARGET_DAYS, fee_pct=FEE,
        initial_capital=CAPITAL, split_name="val",
    )
    print_evaluation(val_ev, "Validation Set")

    # ── Walk-forward evaluation on test set ───────────────────────────────
    print("\n[5/5] Test set — walk-forward (monthly retraining)...")
    test_months = pd.period_range(
        test.index[0].to_period("M"), test.index[-1].to_period("M"), freq="M"
    )

    wf_signals = pd.Series("HOLD", index=test.index)
    wf_proba = pd.Series(0.5, index=test.index)

    # Data available before each test month
    pre_test = pd.concat([train, val])

    for month in test_months:
        month_mask = test.index.to_period("M") == month
        month_idx = test.index[month_mask]
        if len(month_idx) == 0:
            continue

        # Retrain on all data available before this month
        available = pd.concat([pre_test, test[test.index < month_idx[0]]])
        av_train, av_val, _ = split_data(available, train_frac=0.75, val_frac=0.25)

        try:
            m_model, _ = train_model(av_train, feature_cols, n_splits=3, verbose=False)
            m_cal = calibrate_model(m_model, av_val, feature_cols, TARGET_DAYS)
        except Exception:
            continue

        from src.ml.trainer import prepare_xy
        X_month, _ = prepare_xy(test.loc[month_idx], feature_cols, TARGET_DAYS)
        if X_month.empty:
            continue

        proba = m_cal.predict_proba(X_month)[:, 1]
        signals = ["BUY" if p > 0.60 else "SELL" if p < 0.40 else "HOLD" for p in proba]
        wf_signals.loc[X_month.index] = signals
        wf_proba.loc[X_month.index] = proba

    # Build walk-forward signals DataFrame
    wf_df = test_raw.copy()
    wf_df["signal"] = wf_signals
    wf_df["signal_strength"] = 1
    wf_df["rationale"] = "ML-WF"

    from src.backtest.engine import run_backtest
    from src.tuning.metrics import swing_metrics
    wf_result = run_backtest(wf_df, initial_capital=CAPITAL, fee_pct=FEE)
    wf_sm = swing_metrics(wf_result, "test_wf", FEE)

    # One-shot test evaluation (simpler but slightly optimistic)
    print("\n  One-shot test evaluation (calibrated model, no retraining):")
    test_ev = evaluate_ml(
        calibrated, test, feature_cols, TARGET_DAYS, fee_pct=FEE,
        initial_capital=CAPITAL, split_name="test",
    )
    print_evaluation(test_ev, "Test Set (one-shot)")

    # Walk-forward summary
    print(f"\n  Walk-forward test:  ret={wf_sm['total_return_pct']:+.1f}%  "
          f"BH={wf_sm['buy_hold_return_pct']:+.1f}%  "
          f"α={wf_sm['alpha']:+.1f}%  sharpe={wf_sm['sharpe_ratio']:+.3f}  "
          f"hold={wf_sm['avg_hold_days']:.0f}d  trades/mo={wf_sm['trades_per_month']:.1f}")

    # ── Verdict ───────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    ts = test_ev["swing_metrics"]
    real_edge = (
        ts["sharpe_ratio"] > 0.5
        and ts["qualifies_as_swing"]
        and test_ev["vs_bh_significant"]
        and test_ev["stable"]
    )
    regime_wins = val_ev["swing_metrics"]["sharpe_ratio"] > 0.5
    test_sharpe = ts["sharpe_ratio"]

    if real_edge:
        verdict = "(a) REAL EDGE — ML shows genuine swing-trading performance"
        detail = (f"Test Sharpe={test_sharpe:.3f}>0.5, beats B&H p={test_ev['vs_bh_pvalue']:.3f}<0.05, "
                  f"stable={test_ev['stable']}, swing={ts['qualifies_as_swing']}")
        recommendation = "Integrate ML into get_current_signal(). Proceed to Phase 4."
    elif regime_wins:
        verdict = "(b) REGIME WINS — regime filter has edge, ML adds marginal value"
        detail = f"Val Sharpe={val_ev['swing_metrics']['sharpe_ratio']:.3f}>0.5 but test ML Sharpe={test_sharpe:.3f}"
        recommendation = "Use regime-filtered baseline in app. ML as optional overlay."
    else:
        verdict = "(c) HONEST CEILING — nothing reliably beats B&H on this dataset"
        detail = (f"Test Sharpe={test_sharpe:.3f}, p={test_ev['vs_bh_pvalue']:.3f}. "
                  "ML AUC and confluence both insufficient for reliable swing trading.")
        recommendation = ("App becomes market-watching tool + DCA mode as recommended default. "
                          "Signals displayed but clearly labelled as exploratory.")

    print(f"Verdict: {verdict}")
    print(f"Detail:  {detail}")
    print(f"Action:  {recommendation}")
    print("=" * 70)

    # Store verdict for strategy.py update
    return {
        "verdict": verdict[1],  # "a", "b", or "c"
        "model": calibrated,
        "feature_cols": feature_cols,
        "test_ev": test_ev,
        "wf_sm": wf_sm,
    }


if __name__ == "__main__":
    main()
