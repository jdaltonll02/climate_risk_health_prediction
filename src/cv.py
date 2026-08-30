"""Minimal, library-agnostic stratified K-fold engine shared by the baseline and every variant.

Each caller supplies a `fit_predict_fn(X_train, y_train, X_val, y_val) -> (fitted_model, val_proba)`
closure that knows how to fit its particular estimator (LightGBM/CatBoost/XGBoost all have
slightly different `.fit()` signatures for categoricals and early stopping) — this module only
owns the fold splitting and OOF bookkeeping.
"""

import numpy as np
from sklearn.model_selection import StratifiedKFold


def run_kfold(fit_predict_fn, X, y, n_splits=5, seed=42):
    """Run one stratified K-fold CV pass. Returns (oof_pred, fold_models, fold_val_indices)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_pred = np.zeros(len(X))
    fold_models = []
    fold_val_indices = []

    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model, val_pred = fit_predict_fn(X_train, y_train, X_val, y_val)

        oof_pred[val_idx] = val_pred
        fold_models.append(model)
        fold_val_indices.append(val_idx)

    return oof_pred, fold_models, fold_val_indices
