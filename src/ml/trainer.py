"""LightGBM trainer with TimeSeriesSplit cross-validation.

Target: will close price be higher in N days? (binary classification)
All features must already be lag-1 shifted before calling train_model().
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

TARGET_DAYS = 7

_PARAM_GRID = {
    "n_estimators": [100, 300],
    "max_depth": [3, 5],
    "learning_rate": [0.05, 0.10],
}


def make_target(df: pd.DataFrame, n: int = TARGET_DAYS) -> pd.Series:
    """Return binary target: 1 if close[t+n] > close[t], else 0.

    Last n rows will be NaN — drop them before training.
    """
    return (df["close"].shift(-n) > df["close"]).astype(float)


def prepare_xy(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_days: int = TARGET_DAYS,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build X and y, lag features by 1 bar, drop rows with NaN."""
    target = make_target(df, target_days)

    # Lag features by 1 bar to prevent same-bar look-ahead
    X = df[feature_cols].shift(1)

    combined = X.copy()
    combined["__target__"] = target
    combined = combined.dropna()

    y = combined.pop("__target__")
    return combined, y


def train_model(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    n_splits: int = 5,
    target_days: int = TARGET_DAYS,
    verbose: bool = True,
) -> tuple[XGBClassifier, dict]:
    """Train LightGBM with TimeSeriesSplit grid search. Returns (best_model, cv_metrics)."""
    X, y = prepare_xy(train_df, feature_cols, target_days)

    if verbose:
        print(f"  Training set: {len(X)} samples, {len(feature_cols)} features")
        print(f"  Target balance: {y.mean():.1%} positive ({target_days}d up)")

    tscv = TimeSeriesSplit(n_splits=n_splits, gap=target_days)

    param_combos = [
        dict(zip(_PARAM_GRID.keys(), vals))
        for vals in itertools.product(*_PARAM_GRID.values())
    ]

    best_auc = -1.0
    best_params = param_combos[0]

    if verbose:
        print(f"  Grid: {len(param_combos)} combinations × {n_splits} CV folds")

    for params in param_combos:
        fold_aucs = []
        for train_idx, val_idx in tscv.split(X):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = XGBClassifier(
                    **params,
                    random_state=42,
                    verbosity=0,
                    n_jobs=1,
                    eval_metric="logloss",
                )
                model.fit(X_tr, y_tr)

            proba = model.predict_proba(X_val)[:, 1]
            # AUC via Mann-Whitney U (no sklearn dependency in inner loop)
            pos = proba[y_val == 1]
            neg = proba[y_val == 0]
            if len(pos) == 0 or len(neg) == 0:
                fold_aucs.append(0.5)
            else:
                auc = np.mean([p > n for p in pos for n in neg])
                fold_aucs.append(auc)

        mean_auc = float(np.mean(fold_aucs))
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_params = params

    if verbose:
        print(f"  Best CV AUC: {best_auc:.4f}  params: {best_params}")

    # Retrain on full training set with best params
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final_model = XGBClassifier(
            **best_params,
            random_state=42,
            verbosity=0,
            n_jobs=1,
            eval_metric="logloss",
        )
        final_model.fit(X, y)

    cv_metrics = {
        "best_cv_auc": round(best_auc, 4),
        "best_params": best_params,
        "n_train_samples": len(X),
        "target_days": target_days,
        "feature_cols": feature_cols,
    }

    return final_model, cv_metrics
