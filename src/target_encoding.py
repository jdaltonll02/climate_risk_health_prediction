"""K-fold target encoding, safe against label leakage.

Each row's own target value is never used to compute its own encoded value: the encoding for a
row is always derived from a fold that excludes it. This is shared infrastructure (used by
src.variants.target_encoding) rather than variant-specific logic.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def fit_kfold_target_encoding(train_df, column, target, n_splits=5, smoothing=20, seed=42):
    """Return (train_encoded, category_stats, global_mean).

    train_encoded: a Series aligned to train_df.index, where each row's encoding is computed
        from a K-fold split that excludes that row (and its own fold-mates) from the mean.
    category_stats: the smoothed mean per category computed from the FULL training set — use
        this (via apply_target_encoding) to encode the test set, which never sees any target.
    """
    global_mean = train_df[target].mean()
    encoded = pd.Series(np.nan, index=train_df.index, dtype=float)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_train_idx, fold_val_idx in skf.split(train_df, train_df[target]):
        fold_train = train_df.iloc[fold_train_idx]
        stats = fold_train.groupby(column, observed=True)[target].agg(["mean", "count"])
        smoothed = (stats["mean"] * stats["count"] + global_mean * smoothing) / (
            stats["count"] + smoothing
        )
        val_categories = train_df.iloc[fold_val_idx][column]
        encoded.iloc[fold_val_idx] = val_categories.map(smoothed).fillna(global_mean).to_numpy()

    full_stats = train_df.groupby(column, observed=True)[target].agg(["mean", "count"])
    full_smoothed = (full_stats["mean"] * full_stats["count"] + global_mean * smoothing) / (
        full_stats["count"] + smoothing
    )

    return encoded, full_smoothed, global_mean


def apply_target_encoding(series: pd.Series, category_stats: pd.Series, global_mean: float) -> pd.Series:
    return series.map(category_stats).fillna(global_mean)
