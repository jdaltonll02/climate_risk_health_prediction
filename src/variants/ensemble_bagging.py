"""Variant 1: multi-seed bagging + multi-model ensemble.

Same feature set as the baseline (src.features) — this variant changes only how the model is
built, not the data. Three model families (LightGBM, CatBoost, XGBoost) each run independent
stratified 5-fold CV under several random seeds; a family's OOF/test prediction is the mean over
its seeds (bagging), and the final prediction is the mean over the three families' predictions
(ensembling). Averaging many independently-fit models reduces variance versus any single model —
this is the standard bagging+ensembling lift, with no new data or hyperparameter tuning involved.

Usage:
    python -m src.variants.ensemble_bagging
"""

import json
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier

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
    plot_roc_curve_comparison,
)

VARIANT_NAME = "ensemble_bagging"
PATHS = config.get_variant_paths(VARIANT_NAME)

SEEDS = [42, 202, 2024]
N_SPLITS = config.N_SPLITS
EARLY_STOPPING_ROUNDS = config.EARLY_STOPPING_ROUNDS


def _lgbm_fit_predict(seed, categorical_columns):
    params = dict(config.LGBM_PARAMS)
    params["random_state"] = seed

    def fit_predict(X_train, y_train, X_val, y_val):
        model = lgb.LGBMClassifier(**params)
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


def _catboost_fit_predict(seed, categorical_columns):
    def fit_predict(X_train, y_train, X_val, y_val):
        model = CatBoostClassifier(
            iterations=3000,
            learning_rate=0.03,
            random_state=seed,
            eval_metric="AUC",
            verbose=False,
        )
        model.fit(
            X_train,
            y_train,
            cat_features=categorical_columns,
            eval_set=(X_val, y_val),
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            verbose=False,
        )
        return model, model.predict_proba(X_val)[:, 1]

    return fit_predict


def _xgboost_fit_predict(seed, categorical_columns):
    def fit_predict(X_train, y_train, X_val, y_val):
        model = xgb.XGBClassifier(
            n_estimators=3000,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            tree_method="hist",
            enable_categorical=True,
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            eval_metric="auc",
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        return model, model.predict_proba(X_val)[:, 1]

    return fit_predict


MODEL_FAMILIES = {
    "lightgbm": _lgbm_fit_predict,
    "catboost": _catboost_fit_predict,
    "xgboost": _xgboost_fit_predict,
}


def run_training(train_raw: pd.DataFrame = None) -> dict:
    if train_raw is None:
        train_raw, _ = load_raw_data()

    train_df = build_features(train_raw)
    feature_columns, categorical_columns = get_feature_columns(train_df)

    X = train_df[feature_columns]
    y = train_df[config.TARGET]

    family_oof = {}
    family_models = {}  # family -> {seed: [fold_models]}
    family_scores = {}
    lgbm_importances = np.zeros(len(feature_columns))

    for family_name, fit_predict_factory in MODEL_FAMILIES.items():
        seed_oof_sum = np.zeros(len(X))
        family_models[family_name] = {}

        for seed in SEEDS:
            fit_predict_fn = fit_predict_factory(seed, categorical_columns)
            oof_pred, fold_models, _ = run_kfold(fit_predict_fn, X, y, n_splits=N_SPLITS, seed=seed)
            seed_oof_sum += oof_pred
            family_models[family_name][seed] = fold_models

            if family_name == "lightgbm":
                for model in fold_models:
                    lgbm_importances += model.booster_.feature_importance(importance_type="gain")

            seed_scores = compute_scores(y.to_numpy(), oof_pred)
            print(
                f"[{family_name}] seed={seed} "
                f"| F1={seed_scores['f1']:.4f} AUC={seed_scores['auc']:.4f} "
                f"Final={seed_scores['final_score']:.4f}"
            )

        family_oof[family_name] = seed_oof_sum / len(SEEDS)
        family_scores[family_name] = compute_scores(y.to_numpy(), family_oof[family_name])
        print(
            f"[{family_name}] BAGGED ({len(SEEDS)} seeds) "
            f"| F1={family_scores[family_name]['f1']:.4f} "
            f"AUC={family_scores[family_name]['auc']:.4f} "
            f"Final={family_scores[family_name]['final_score']:.4f}\n"
        )

    ensemble_oof = np.mean(list(family_oof.values()), axis=0)
    ensemble_scores = compute_scores(y.to_numpy(), ensemble_oof)
    print(
        f"ENSEMBLE (mean of {list(MODEL_FAMILIES)}) "
        f"| F1={ensemble_scores['f1']:.4f} AUC={ensemble_scores['auc']:.4f} "
        f"Final={ensemble_scores['final_score']:.4f}"
    )

    feature_importance = (
        pd.DataFrame(
            {
                "feature": feature_columns,
                "gain": lgbm_importances / (len(SEEDS) * N_SPLITS),
            }
        )
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "family_models": family_models,
        "feature_columns": feature_columns,
        "categorical_columns": categorical_columns,
        "family_oof": family_oof,
        "family_scores": family_scores,
        "ensemble_oof": ensemble_oof,
        "ensemble_scores": ensemble_scores,
        "feature_importance": feature_importance,
        "train_ids": train_df[config.ID_COL],
        "y_true": y,
    }


def save_artifacts(result: dict) -> None:
    joblib.dump(
        {
            "family_models": result["family_models"],
            "feature_columns": result["feature_columns"],
            "categorical_columns": result["categorical_columns"],
            "seeds": SEEDS,
        },
        PATHS.model_artifact,
    )

    metrics_payload = {
        "variant": VARIANT_NAME,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seeds": SEEDS,
        "n_splits": N_SPLITS,
        "families": list(MODEL_FAMILIES),
        "family_scores": result["family_scores"],
        "ensemble_scores": result["ensemble_scores"],
    }
    with open(PATHS.metrics_json, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    oof_df = pd.DataFrame({config.ID_COL: result["train_ids"], "y_true": result["y_true"]})
    for family_name, oof in result["family_oof"].items():
        oof_df[f"oof_{family_name}"] = oof
    oof_df["oof_ensemble"] = result["ensemble_oof"]
    oof_df.to_csv(PATHS.oof_predictions, index=False)

    result["feature_importance"].to_csv(PATHS.feature_importance, index=False)

    y_true = result["y_true"]
    plot_confusion_matrix(y_true, result["ensemble_oof"], save_path=PATHS.confusion_matrix_plot)
    plot_feature_importance(result["feature_importance"], save_path=PATHS.feature_importance_plot)
    plot_roc_curve(y_true, result["ensemble_oof"], save_path=PATHS.roc_curve_plot)
    plot_precision_recall_curve(y_true, result["ensemble_oof"], save_path=PATHS.pr_curve_plot)
    plot_probability_distribution(
        y_true, result["ensemble_oof"], save_path=PATHS.probability_distribution_plot
    )
    oof_by_model = dict(result["family_oof"])
    oof_by_model["ensemble"] = result["ensemble_oof"]
    plot_roc_curve_comparison(
        y_true, oof_by_model, save_path=PATHS.plots_dir / "roc_curve_comparison.png"
    )
    plt.close("all")

    print(f"\nSaved model checkpoints to {PATHS.checkpoint_dir}")
    print(f"Saved metrics to {PATHS.metrics_dir}")
    print(f"Saved plots to {PATHS.plots_dir}")


def run_prediction(test_raw: pd.DataFrame = None, artifact: dict = None) -> pd.DataFrame:
    if artifact is None:
        artifact = joblib.load(PATHS.model_artifact)
    if test_raw is None:
        _, test_raw = load_raw_data()

    test_df = build_features(test_raw)
    X_test = test_df[artifact["feature_columns"]]

    family_preds = []
    for family_name, seed_models in artifact["family_models"].items():
        seed_preds = []
        for seed, fold_models in seed_models.items():
            fold_preds = np.column_stack(
                [model.predict_proba(X_test)[:, 1] for model in fold_models]
            )
            seed_preds.append(fold_preds.mean(axis=1))
        family_preds.append(np.mean(seed_preds, axis=0))

    test_proba = np.mean(family_preds, axis=0)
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
    submission = run_prediction(artifact={
        "family_models": result["family_models"],
        "feature_columns": result["feature_columns"],
        "categorical_columns": result["categorical_columns"],
    })
    save_submission(submission)
