"""Train a LightGBM classifier with stratified K-fold cross-validation.

Usage:
    python -m src.train

Produces (under outputs/):
    checkpoints/lightgbm_folds.joblib   - list of fitted LGBMClassifier, one per fold
    checkpoints/fold_{i}.txt            - native LightGBM booster checkpoint per fold
    metrics/metrics.json                - per-fold and OOF F1 / ROC-AUC / final score
    metrics/oof_predictions.csv         - out-of-fold probabilities for the training set
    metrics/feature_importance.csv      - gain importance averaged across folds
    plots/confusion_matrix.png
    plots/feature_importance.png
    plots/roc_curve.png
    plots/precision_recall_curve.png
    plots/probability_distribution.png
"""

import json
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src import config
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


def run_training(train_raw: pd.DataFrame = None) -> dict:
    if train_raw is None:
        train_raw, _ = load_raw_data()

    train_df = build_features(train_raw)
    feature_columns, categorical_columns = get_feature_columns(train_df)

    X = train_df[feature_columns]
    y = train_df[config.TARGET]

    skf = StratifiedKFold(n_splits=config.N_SPLITS, shuffle=True, random_state=config.SEED)

    oof_pred = np.zeros(len(X))
    fold_models = []
    fold_metrics = []
    importances = np.zeros(len(feature_columns))

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = lgb.LGBMClassifier(**config.LGBM_PARAMS)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            categorical_feature=categorical_columns,
            callbacks=[
                lgb.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )

        oof_pred[val_idx] = model.predict_proba(X_val)[:, 1]
        fold_models.append(model)
        importances += model.booster_.feature_importance(importance_type="gain")

        fold_scores = compute_scores(y_val.to_numpy(), oof_pred[val_idx])
        fold_metrics.append(
            {"fold": fold + 1, "best_iteration": int(model.best_iteration_), **fold_scores}
        )
        print(
            f"Fold {fold + 1}/{config.N_SPLITS} "
            f"| best_iter={model.best_iteration_} "
            f"| F1={fold_scores['f1']:.4f} AUC={fold_scores['auc']:.4f} "
            f"Final={fold_scores['final_score']:.4f}"
        )

    oof_scores = compute_scores(y.to_numpy(), oof_pred)
    print(
        f"\nOOF | F1={oof_scores['f1']:.4f} AUC={oof_scores['auc']:.4f} "
        f"Final={oof_scores['final_score']:.4f}"
    )

    feature_importance = (
        pd.DataFrame({"feature": feature_columns, "gain": importances / config.N_SPLITS})
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "fold_models": fold_models,
        "feature_columns": feature_columns,
        "categorical_columns": categorical_columns,
        "oof_pred": oof_pred,
        "fold_metrics": fold_metrics,
        "oof_scores": oof_scores,
        "feature_importance": feature_importance,
        "train_ids": train_df[config.ID_COL],
        "y_true": y,
    }


def save_artifacts(result: dict) -> None:
    # --- checkpoints -------------------------------------------------------------
    joblib.dump(
        {
            "fold_models": result["fold_models"],
            "feature_columns": result["feature_columns"],
            "categorical_columns": result["categorical_columns"],
        },
        config.MODEL_ARTIFACT_PATH,
    )
    for fold, model in enumerate(result["fold_models"]):
        model.booster_.save_model(config.FOLD_CHECKPOINT_TEMPLATE.format(fold=fold + 1))

    # --- metrics -------------------------------------------------------------------
    metrics_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_splits": config.N_SPLITS,
        "early_stopping_rounds": config.EARLY_STOPPING_ROUNDS,
        "params": config.LGBM_PARAMS,
        "fold_metrics": result["fold_metrics"],
        "oof_scores": result["oof_scores"],
    }
    with open(config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    pd.DataFrame(
        {
            config.ID_COL: result["train_ids"],
            "y_true": result["y_true"],
            "oof_pred": result["oof_pred"],
        }
    ).to_csv(config.OOF_PREDICTIONS_PATH, index=False)

    result["feature_importance"].to_csv(config.FEATURE_IMPORTANCE_PATH, index=False)

    # --- plots -----------------------------------------------------------------------
    y_true = result["y_true"]
    oof_pred = result["oof_pred"]

    plot_confusion_matrix(y_true, oof_pred, save_path=config.CONFUSION_MATRIX_PLOT_PATH)
    plot_feature_importance(
        result["feature_importance"], save_path=config.FEATURE_IMPORTANCE_PLOT_PATH
    )
    plot_roc_curve(y_true, oof_pred, save_path=config.ROC_CURVE_PLOT_PATH)
    plot_precision_recall_curve(y_true, oof_pred, save_path=config.PR_CURVE_PLOT_PATH)
    plot_probability_distribution(
        y_true, oof_pred, save_path=config.PROBABILITY_DISTRIBUTION_PLOT_PATH
    )
    plt.close("all")

    print(f"\nSaved model checkpoints to {config.CHECKPOINT_DIR}")
    print(f"Saved metrics to {config.METRICS_DIR}")
    print(f"Saved plots to {config.PLOTS_DIR}")


if __name__ == "__main__":
    result = run_training()
    save_artifacts(result)
