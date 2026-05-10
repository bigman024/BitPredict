"""ML evaluation: classification metrics + trading metrics + stability analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.backtest.engine import run_backtest
from src.ml.calibrator import calibration_table
from src.ml.trainer import prepare_xy
from src.signals.generator import generate_signals
from src.tuning.metrics import swing_metrics

# Signal thresholds: translate probabilities → BUY / SELL / HOLD
BUY_THRESHOLD = 0.60
SELL_THRESHOLD = 0.40


def proba_to_signal(proba: np.ndarray) -> list[str]:
    return [
        "BUY" if p > BUY_THRESHOLD else "SELL" if p < SELL_THRESHOLD else "HOLD"
        for p in proba
    ]


def _bootstrap_pvalue(strategy_returns: pd.Series, bh_daily_return: float, n: int = 10_000) -> float:
    """Bootstrap p-value: does strategy beat buy-and-hold?"""
    rng = np.random.default_rng(42)
    vals = strategy_returns.dropna().values
    if len(vals) == 0:
        return 1.0
    boot = np.array([rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(n)])
    return float(np.mean(boot <= bh_daily_return))


def evaluate_ml(
    model,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    target_days: int = 7,
    fee_pct: float = 0.001,
    initial_capital: float = 10_000.0,
    split_name: str = "test",
) -> dict:
    """Full ML evaluation: classification + trading + stability."""
    X_test, y_test = prepare_xy(test_df, feature_cols, target_days)
    proba = model.predict_proba(X_test)[:, 1]
    y_pred = (proba > 0.5).astype(int)

    # ── Classification metrics ─────────────────────────────────────────────
    auc = float(roc_auc_score(y_test, proba))
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))

    # ── Calibration table ─────────────────────────────────────────────────
    cal_table = calibration_table(model, test_df, feature_cols, target_days)
    mean_cal_error = float(cal_table["calibration_error"].mean()) if not cal_table.empty else 1.0

    # ── Trading metrics ───────────────────────────────────────────────────
    # Inject ML signals into the test DataFrame
    signals_series = pd.Series("HOLD", index=test_df.index)
    proba_series = pd.Series(0.5, index=test_df.index)
    proba_series.loc[X_test.index] = proba
    signals_series.loc[X_test.index] = pd.Series(proba_to_signal(proba), index=X_test.index)

    ml_df = test_df.copy()
    ml_df["signal"] = signals_series
    ml_df["signal_strength"] = ((proba_series - 0.5).abs() * 6).clip(0, 3).round().astype(int)
    ml_df["rationale"] = "ML"

    result = run_backtest(ml_df, initial_capital=initial_capital, fee_pct=fee_pct)
    sm = swing_metrics(result, split_name, fee_pct)

    # Statistical significance
    eq = result["equity_curve"]
    daily_ret = eq.pct_change().dropna()
    bh_daily = (1 + sm["buy_hold_return_pct"] / 100) ** (1 / max(len(daily_ret), 1)) - 1
    p_val = _bootstrap_pvalue(daily_ret, bh_daily)

    # ── Feature importance ────────────────────────────────────────────────
    # CalibratedModel exposes feature_importances_ directly; fall back for others
    imp = getattr(model, "feature_importances_", None)
    if imp is None:
        base = getattr(model, "_model", model)
        imp = getattr(base, "feature_importances_", np.zeros(len(feature_cols)))

    feat_importance = sorted(
        zip(feature_cols, imp), key=lambda x: x[1], reverse=True
    )[:10]

    # ── Rolling 90-day Sharpe on test set ────────────────────────────────
    rolling_sharpe = (
        daily_ret.rolling(90)
        .apply(lambda x: x.mean() / x.std() * np.sqrt(365) if x.std() > 0 else 0.0)
        .dropna()
    )
    sharpe_range = float(rolling_sharpe.max() - rolling_sharpe.min()) if len(rolling_sharpe) > 0 else 0.0
    stable = sharpe_range < 2.0

    return {
        # Classification
        "auc": round(auc, 4),
        "accuracy": round(acc, 3),
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3),
        "mean_calibration_error": round(mean_cal_error, 3),
        "calibration_table": cal_table,
        # Trading
        "swing_metrics": sm,
        "vs_bh_pvalue": round(p_val, 3),
        "vs_bh_significant": p_val < 0.05,
        # Stability
        "rolling_sharpe_range": round(sharpe_range, 3),
        "stable": stable,
        # Feature importance
        "top_features": feat_importance,
    }


def print_evaluation(ev: dict, title: str = "ML Evaluation") -> None:
    sm = ev["swing_metrics"]
    print(f"\n{'─'*60}")
    print(f"{title}")
    print(f"{'─'*60}")
    print(f"  Classification:  AUC={ev['auc']:.3f}  Acc={ev['accuracy']:.3f}  "
          f"P={ev['precision']:.3f}  R={ev['recall']:.3f}  F1={ev['f1']:.3f}")
    print(f"  Cal. error:      {ev['mean_calibration_error']:.3f}  (0=perfect)")
    print()
    swing_ok = "✓" if sm["qualifies_as_swing"] else "✗"
    sig = "✓" if ev["vs_bh_significant"] else "✗"
    print(f"  Trading:  ret={sm['total_return_pct']:+.1f}%  BH={sm['buy_hold_return_pct']:+.1f}%"
          f"  α={sm['alpha']:+.1f}%  sharpe={sm['sharpe_ratio']:+.3f}")
    print(f"            hold={sm['avg_hold_days']:.0f}d{swing_ok}  trades/mo={sm['trades_per_month']:.1f}"
          f"  fee_drag={sm['fee_drag_pct']:.2f}%  p={ev['vs_bh_pvalue']:.3f}{sig}")
    print(f"  Stability: rolling 90d Sharpe range={ev['rolling_sharpe_range']:.2f}"
          f"  {'stable' if ev['stable'] else '⚠ unstable'}")
    print()
    print("  Top features:")
    for feat, imp in ev["top_features"]:
        bar = "█" * max(1, int(imp / max(ev["top_features"][0][1], 1e-9) * 20))
        print(f"    {feat:<22} {bar}")

    if not ev["calibration_table"].empty:
        print()
        print("  Calibration (predicted prob vs actual win rate):")
        for _, row in ev["calibration_table"].iterrows():
            err = "⚠" if row["calibration_error"] > 0.15 else ""
            print(f"    {row['bucket']}  n={row['n_samples']:>4}  "
                  f"pred={row['pred_prob']:.2f}  actual={row['actual_rate']:.2f}  "
                  f"err={row['calibration_error']:.2f}{err}")
