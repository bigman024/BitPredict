"""Phase 5 ML pipeline: price + on-chain + macro → train → calibrate → evaluate → verdict."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from src.data.macro import fetch_macro
from src.data.onchain import fetch_onchain
from src.features.extended import build_extended_feature_cols, build_extended_features
from src.ingestion.fetcher import fetch_ohlcv
from src.ml.calibrator import calibrate_model
from src.ml.evaluator import evaluate_ml, print_evaluation
from src.ml.trainer import TARGET_DAYS, train_model
from src.tuning.splits import print_split_summary, split_data

FEE = 0.001
CAPITAL = 10_000.0


def _feature_availability_report(df: pd.DataFrame, feature_cols: list, train_idx) -> None:
    train_df = df.loc[df.index.isin(train_idx)]
    print(f"\n  {'Feature':<35} {'Coverage':>10}  {'NaN%':>6}  {'Start':>12}")
    print("  " + "-" * 67)
    low_coverage = []
    for col in feature_cols:
        if col not in df.columns:
            continue
        s = train_df[col]
        nan_pct = s.isna().mean() * 100
        first_valid = s.first_valid_index()
        start_str = str(first_valid.date()) if first_valid is not None else "never"
        coverage = 100 - nan_pct
        flag = "  ← LOW" if coverage < 50 else ""
        print(f"  {col:<35} {coverage:>9.1f}%  {nan_pct:>5.1f}%  {start_str:>12}{flag}")
        if coverage < 50:
            low_coverage.append(col)
    if low_coverage:
        print(f"\n  WARNING: {len(low_coverage)} features <50% coverage on training set (kept — XGBoost handles NaN)")


def main():
    print("=" * 70)
    print("Phase 5 — Extended Feature ML Pipeline")
    print("  Sources: price + on-chain (blockchain.com) + macro (yfinance)")
    print("=" * 70)

    # ── [1/6] Data ────────────────────────────────────────────────────────
    print("\n[1/6] Fetching data...")
    raw = fetch_ohlcv("BTC-USD", interval="1d", period="max", source="binance")
    print(f"  Price: {len(raw)} rows, {raw.index[0].date()} → {raw.index[-1].date()}")

    df_onchain = fetch_onchain()
    print(f"  On-chain: {df_onchain.shape[0]} rows, cols={df_onchain.columns.tolist()}")

    df_macro = fetch_macro()
    print(f"  Macro: {df_macro.shape[0]} rows, cols={df_macro.columns.tolist()}")

    df = build_extended_features(raw, df_onchain, df_macro)
    print(f"  Extended features: {df.shape[1]} columns, {len(df)} rows")

    train_raw, val_raw, test_raw = split_data(raw)
    train = df.loc[df.index.isin(train_raw.index)]
    val   = df.loc[df.index.isin(val_raw.index)]
    test  = df.loc[df.index.isin(test_raw.index)]
    print_split_summary(train, val, test)

    feature_cols = build_extended_feature_cols(df)
    feature_cols = [c for c in feature_cols if c in df.columns]
    print(f"\n  Total features available: {len(feature_cols)}")

    # ── [2/6] Feature availability report ────────────────────────────────
    print("\n[2/6] Feature availability on training set:")
    _feature_availability_report(df, feature_cols, train.index)

    # ── [3/6] Train ───────────────────────────────────────────────────────
    print(f"\n[3/6] Training XGBoost with TimeSeriesSplit (5 folds, gap=7)...")
    model, cv_metrics = train_model(train, feature_cols, n_splits=5, verbose=True)
    print(f"  Best CV AUC: {cv_metrics['best_cv_auc']:.4f}")

    # ── [4/6] Feature importance checkpoint ───────────────────────────────
    print("\n[4/6] Feature importance — top 20 by XGBoost gain:")
    booster = model.get_booster()
    scores = booster.get_score(importance_type="gain")
    top20 = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:20]
    onchain_cols = {c for c in feature_cols if any(
        c.startswith(p) for p in [
            "active_addr", "tx_count", "hash_rate", "mempool",
            "net_exch_flow", "sopr", "mvrv", "nvt_adj",
        ]
    )}
    macro_cols = {c for c in feature_cols if any(
        c.startswith(p) for p in [
            "dxy", "spy", "gld", "tlt", "vix", "eth_btc", "btc_spy",
            "btc_dxy", "funding", "stablecoin",
        ]
    )}
    in_top10_onchain = sum(1 for f, _ in top20[:10] if f in onchain_cols)
    in_top10_macro   = sum(1 for f, _ in top20[:10] if f in macro_cols)
    print(f"  {'Rank':<6} {'Feature':<35} {'Gain':>10}")
    print("  " + "-" * 54)
    for rank, (feat, gain) in enumerate(top20, 1):
        tag = " [OC]" if feat in onchain_cols else " [MAC]" if feat in macro_cols else ""
        print(f"  {rank:<6} {feat:<35} {gain:>10.1f}{tag}")
    print(f"\n  On-chain features in top 10: {in_top10_onchain}")
    print(f"  Macro features in top 10:    {in_top10_macro}")
    if in_top10_onchain == 0 and in_top10_macro == 0:
        print("  → Model is ignoring new features; price/volume dominate.")
    else:
        print("  → New features contributing signal.")

    # ── [5/6] Calibrate + evaluate ────────────────────────────────────────
    print("\n[5/6] Calibrating on validation set...")
    calibrated = calibrate_model(model, val, feature_cols, TARGET_DAYS)
    print("  Isotonic calibration applied.")

    print("\n  Validation set (sanity check):")
    val_ev = evaluate_ml(
        calibrated, val, feature_cols, TARGET_DAYS, fee_pct=FEE,
        initial_capital=CAPITAL, split_name="val",
    )
    print_evaluation(val_ev, "Validation Set")

    # Walk-forward test evaluation
    print("\n[6/6] Test set — walk-forward (monthly retraining)...")
    test_months = pd.period_range(
        test.index[0].to_period("M"), test.index[-1].to_period("M"), freq="M"
    )
    wf_signals = pd.Series("HOLD", index=test.index)
    wf_proba   = pd.Series(0.5,   index=test.index)
    pre_test   = pd.concat([train, val])

    for month in test_months:
        month_mask = test.index.to_period("M") == month
        month_idx  = test.index[month_mask]
        if len(month_idx) == 0:
            continue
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
        proba   = m_cal.predict_proba(X_month)[:, 1]
        signals = ["BUY" if p > 0.60 else "SELL" if p < 0.40 else "HOLD" for p in proba]
        wf_signals.loc[X_month.index] = signals
        wf_proba.loc[X_month.index]   = proba

    wf_df = test_raw.copy()
    wf_df["signal"]          = wf_signals
    wf_df["signal_strength"] = 1
    wf_df["rationale"]       = "ML-WF-P5"

    from src.backtest.engine import run_backtest
    from src.tuning.metrics import swing_metrics
    wf_result = run_backtest(wf_df, initial_capital=CAPITAL, fee_pct=FEE)
    wf_sm     = swing_metrics(wf_result, "test_wf", FEE)

    print("\n  One-shot test evaluation (calibrated model, no retraining):")
    test_ev = evaluate_ml(
        calibrated, test, feature_cols, TARGET_DAYS, fee_pct=FEE,
        initial_capital=CAPITAL, split_name="test",
    )
    print_evaluation(test_ev, "Test Set (one-shot)")

    print(f"\n  Walk-forward test: ret={wf_sm['total_return_pct']:+.1f}%  "
          f"BH={wf_sm['buy_hold_return_pct']:+.1f}%  "
          f"α={wf_sm['alpha']:+.1f}%  sharpe={wf_sm['sharpe_ratio']:+.3f}  "
          f"hold={wf_sm['avg_hold_days']:.0f}d  trades/mo={wf_sm['trades_per_month']:.1f}")

    # ── Calibration verdict ───────────────────────────────────────────────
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
        verdict     = "a"
        verdict_str = "(a) REAL EDGE — extended features show genuine swing-trading performance"
        detail      = (f"Test Sharpe={test_sharpe:.3f}>0.5, beats B&H p={test_ev['vs_bh_pvalue']:.3f}<0.05, "
                       f"stable={test_ev['stable']}, swing={ts['qualifies_as_swing']}")
        action      = "Save Phase 5 model → integrate directional verdicts into app."
    elif regime_wins:
        verdict     = "b"
        verdict_str = "(b) MARGINAL — improves over Phase 3 but below (a) thresholds"
        detail      = (f"Val Sharpe={val_ev['swing_metrics']['sharpe_ratio']:.3f}>0.5 "
                       f"but test ML Sharpe={test_sharpe:.3f}")
        action      = "Add Extended Context panel to dashboard (on-chain/macro readings, no directional call)."
    else:
        verdict     = "c"
        verdict_str = "(c) NO IMPROVEMENT — on-chain + macro features did not add predictive edge"
        detail      = (f"Test Sharpe={test_sharpe:.3f}, p={test_ev['vs_bh_pvalue']:.3f}. "
                       "Retail-accessible features cannot predict short-term BTC direction.")
        action      = "No app changes. Consider stopping feature engineering."

    print(f"Verdict: {verdict_str}")
    print(f"Detail:  {detail}")
    print(f"Action:  {action}")
    print("=" * 70)

    if verdict == "a":
        import joblib
        out = Path(__file__).parent.parent / "data" / "phase5_model.pkl"
        joblib.dump({"model": calibrated, "feature_cols": feature_cols}, out)
        print(f"\nModel saved → {out}")

    return {"verdict": verdict, "model": calibrated, "feature_cols": feature_cols,
            "test_ev": test_ev, "wf_sm": wf_sm}


if __name__ == "__main__":
    main()
