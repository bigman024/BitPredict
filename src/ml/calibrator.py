"""Probability calibration via isotonic regression.

sklearn 1.6+ removed cv='prefit' from CalibratedClassifierCV.
We implement calibration directly: fit IsotonicRegression on val predictions,
then apply it at inference time via a thin wrapper.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from .trainer import prepare_xy


class CalibratedModel:
    """Wraps a fitted classifier with isotonic calibration.

    Usage mirrors sklearn: call .predict_proba(X)[:, 1] to get calibrated probs.
    """

    def __init__(self, base_model, calibrator: IsotonicRegression) -> None:
        self._model = base_model
        self._cal = calibrator
        # Expose feature_importances_ for evaluator compatibility
        self.feature_importances_ = getattr(base_model, "feature_importances_", None)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        raw = self._model.predict_proba(X)[:, 1]
        calibrated = self._cal.predict(raw)
        calibrated = np.clip(calibrated, 0.0, 1.0)
        return np.column_stack([1 - calibrated, calibrated])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


def calibrate_model(
    model,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    target_days: int = 7,
) -> CalibratedModel:
    """Fit isotonic regression on val_df predictions. Returns CalibratedModel."""
    X_val, y_val = prepare_xy(val_df, feature_cols, target_days)
    raw_proba = model.predict_proba(X_val)[:, 1]

    ir = IsotonicRegression(out_of_bounds="clip")
    ir.fit(raw_proba, y_val.values)

    return CalibratedModel(model, ir)


def calibration_table(
    model,
    df: pd.DataFrame,
    feature_cols: list[str],
    target_days: int = 7,
    n_buckets: int = 10,
) -> pd.DataFrame:
    """Return a table of predicted probability buckets vs. actual win rate."""
    X, y = prepare_xy(df, feature_cols, target_days)
    proba = model.predict_proba(X)[:, 1]

    bucket_edges = np.linspace(0, 1, n_buckets + 1)
    rows = []
    for lo, hi in zip(bucket_edges[:-1], bucket_edges[1:]):
        mask = (proba >= lo) & (proba < hi)
        n = mask.sum()
        if n == 0:
            continue
        actual_rate = float(y[mask].mean())
        pred_mean = float(proba[mask].mean())
        rows.append(
            {
                "bucket": f"{lo:.1f}-{hi:.1f}",
                "n_samples": int(n),
                "pred_prob": round(pred_mean, 3),
                "actual_rate": round(actual_rate, 3),
                "calibration_error": round(abs(pred_mean - actual_rate), 3),
            }
        )

    return pd.DataFrame(rows)
