"""Variant 4: CV-safe target encoding of `district`.

Same model family and CV shape as the baseline (single LightGBM, stratified 5-fold) — this
variant only adds one feature: `district_target_enc`, a smoothed, K-fold-safe target-encoded
version of the coarse district parsed out of `location` (src.features already extracts this).
LightGBM's raw-categorical splits on `district` can only threshold on a handful of the sparser
categories at a time; a direct numeric encoding of "how climate-sensitive is this district
historically" may let the model use that signal more efficiently, especially since only 3 of 6
districts are shared between train and test (see src/features.py's district extraction).

Usage:
    python -m src.variants.target_encoding

NOTE: implemented but not yet executed for real submission — see the project notes for why (this
was staged behind Variants 1 and 2).
"""

import json
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.cv import run_kfold
from src.data_loading import load_raw_data
from src.features import build_features, get_feature_columns
from src.metrics import compute_scores
from src.plots import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_precision_recall_curve,
    plot_probability_distribution,
    plot_roc_curve,
)
from src.target_encoding import apply_target_encoding, fit_kfold_target_encoding

VARIANT_NAME = "target_encoding"
PATHS = config.get_variant_paths(VARIANT_NAME)

N_SPLITS = config.N_SPLITS
EARLY_STOPPING_ROUNDS = config.EARLY_STOPPING_ROUNDS
TARGET_ENCODED_COLUMN = "district"
SMOOTHING = 20


def build_variant_features(train_raw: pd.DataFrame, test_raw: pd.DataFrame):
    """Base engineered features (src.features) plus a target-encoded district column."""
    train_df = build_features(train_raw)
    test_df = build_features(test_raw)

    encoded_train, district_stats, global_mean = fit_kfold_target_encoding(
        train_df,
        column=TARGET_ENCODED_COLUMN,
        target=config.TARGET,
        n_splits=N_SPLITS,
        smoothing=SMOOTHING,
        seed=config.SEED,
    )
    train_df["district_target_enc"] = encoded_train
    test_df["district_target_enc"] = apply_target_encoding(
        test_df[TARGET_ENCODED_COLUMN], district_stats, global_mean
    )
    return train_df, test_df


def _fit_predict_factory(categorical_columns):
    def fit_predict(X_train, y_train, X_val, y_val):
        model = lgb.LGBMClassifier(**config.LGBM_PARAMS)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            categorical_feature=categorical_columns,
            callbacks=[
                lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
        return model, model.predict_proba(X_val)[:, 1]

    return fit_predict


def run_training(train_raw: pd.DataFrame = None, test_raw: pd.DataFrame = None) -> dict:
    if train_raw is None or test_raw is None:
        loaded_train, loaded_test = load_raw_data()
        train_raw = train_raw if train_raw is not None else loaded_train
        test_raw = test_raw if test_raw is not None else loaded_test

    train_df, test_df = build_variant_features(train_raw, test_raw)
    feature_columns, categorical_columns = get_feature_columns(train_df)
    # district_target_enc is picked up automatically by get_feature_columns (not in drop_cols)

    X = train_df[feature_columns]
    y = train_df[config.TARGET]

    fit_predict_fn = _fit_predict_factory(categorical_columns)
    oof_pred, fold_models, _ = run_kfold(fit_predict_fn, X, y, n_splits=N_SPLITS, seed=config.SEED)
    oof_scores = compute_scores(y.to_numpy(), oof_pred)
    print(
        f"OOF | F1={oof_scores['f1']:.4f} AUC={oof_scores['auc']:.4f} "
        f"Final={oof_scores['final_score']:.4f}"
    )

    importances = np.zeros(len(feature_columns))
    for model in fold_models:
        importances += model.booster_.feature_importance(importance_type="gain")
    feature_importance = (
        pd.DataFrame({"feature": feature_columns, "gain": importances / N_SPLITS})
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "fold_models": fold_models,
        "feature_columns": feature_columns,
        "categorical_columns": categorical_columns,
        "oof_pred": oof_pred,
        "oof_scores": oof_scores,
        "feature_importance": feature_importance,
        "train_ids": train_df[config.ID_COL],
        "y_true": y,
        "test_df": test_df,
    }


def save_artifacts(result: dict) -> None:
    joblib.dump(
        {
            "fold_models": result["fold_models"],
            "feature_columns": result["feature_columns"],
            "categorical_columns": result["categorical_columns"],
        },
        PATHS.model_artifact,
    )
    for fold, model in enumerate(result["fold_models"]):
        model.booster_.save_model(PATHS.fold_checkpoint_template.format(fold=fold + 1))

    metrics_payload = {
        "variant": VARIANT_NAME,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_splits": N_SPLITS,
        "target_encoded_column": TARGET_ENCODED_COLUMN,
        "smoothing": SMOOTHING,
        "oof_scores": result["oof_scores"],
    }
    with open(PATHS.metrics_json, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    pd.DataFrame(
        {
            config.ID_COL: result["train_ids"],
            "y_true": result["y_true"],
            "oof_pred": result["oof_pred"],
        }
    ).to_csv(PATHS.oof_predictions, index=False)

    result["feature_importance"].to_csv(PATHS.feature_importance, index=False)

    y_true = result["y_true"]
    oof_pred = result["oof_pred"]
    plot_confusion_matrix(y_true, oof_pred, save_path=PATHS.confusion_matrix_plot)
    plot_feature_importance(result["feature_importance"], save_path=PATHS.feature_importance_plot)
    plot_roc_curve(y_true, oof_pred, save_path=PATHS.roc_curve_plot)
    plot_precision_recall_curve(y_true, oof_pred, save_path=PATHS.pr_curve_plot)
    plot_probability_distribution(
        y_true, oof_pred, save_path=PATHS.probability_distribution_plot
    )
    plt.close("all")

    print(f"\nSaved model checkpoints to {PATHS.checkpoint_dir}")
    print(f"Saved metrics to {PATHS.metrics_dir}")
    print(f"Saved plots to {PATHS.plots_dir}")


def run_prediction(test_df: pd.DataFrame = None, artifact: dict = None) -> pd.DataFrame:
    if artifact is None:
        artifact = joblib.load(PATHS.model_artifact)
    if test_df is None:
        _, test_raw = load_raw_data()
        train_raw, _ = load_raw_data()
        _, test_df = build_variant_features(train_raw, test_raw)

    X_test = test_df[artifact["feature_columns"]]
    fold_preds = np.column_stack(
        [model.predict_proba(X_test)[:, 1] for model in artifact["fold_models"]]
    )
    test_proba = fold_preds.mean(axis=1)
    test_label = (test_proba >= config.DECISION_THRESHOLD).astype(int)

    return pd.DataFrame(
        {
            config.ID_COL: test_df[config.ID_COL],
            config.TARGET_F1: test_label,
            config.TARGET_RAUC: test_proba,
        }
    )


def save_submission(submission: pd.DataFrame, path=None) -> None:
    path = path or PATHS.submission
    submission.to_csv(path, index=False)
    print(f"Saved submission to {path}")
    print(submission[config.TARGET_F1].value_counts(normalize=True))


if __name__ == "__main__":
    result = run_training()
    save_artifacts(result)
    submission = run_prediction(test_df=result["test_df"], artifact={
        "fold_models": result["fold_models"],
        "feature_columns": result["feature_columns"],
        "categorical_columns": result["categorical_columns"],
    })
    save_submission(submission)
