"""Variant 5: combined — stacks the winning ingredients from Variants 1, 2, and 4.

Leaderboard results (Zindi, reported by the user) confirmed all three individually beat the
baseline, with optuna_tuned and ensemble_bagging essentially tied at the top:

    optuna_tuned      Final=0.8239  AUC=0.8359  F1=0.8159
    ensemble_bagging  Final=0.8234  AUC=0.8321  F1=0.8176
    target_encoding   Final=0.8208  AUC=0.8298  F1=0.8148
    baseline          Final=0.8147  AUC=0.8309  F1=0.8040

This variant combines all three ideas into one model:
  - features: the baseline features + `district_target_enc` (Variant 4)
  - the LightGBM ensemble member uses Optuna's best hyperparameters (Variant 2) instead of the
    baseline's hand-picked defaults
  - still bagged across 3 seeds and ensembled with CatBoost + XGBoost (Variant 1)

Usage:
    python -m src.variants.combined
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
from src.features import get_feature_columns
from src.metrics import compute_scores
from src.plots import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_precision_recall_curve,
    plot_probability_distribution,
    plot_roc_curve,
    plot_roc_curve_comparison,
)
from src.variants.target_encoding import build_variant_features

VARIANT_NAME = "combined"
PATHS = config.get_variant_paths(VARIANT_NAME)

SEEDS = [42, 202, 2024]
N_SPLITS = config.N_SPLITS
EARLY_STOPPING_ROUNDS = config.EARLY_STOPPING_ROUNDS


def _load_tuned_lgbm_params() -> dict:
    """Optuna's best params (Variant 2), falling back to the baseline defaults if not yet run."""
    optuna_metrics_path = config.get_variant_paths("optuna_tuned").metrics_json
    if optuna_metrics_path.exists():
        payload = json.loads(optuna_metrics_path.read_text(encoding="utf-8"))
        print(f"Using optuna_tuned's best params (trial #{payload['best_trial']})")
        return payload["best_params"]
    print("optuna_tuned has not been run yet — falling back to config.LGBM_PARAMS")
    return dict(config.LGBM_PARAMS)


TUNED_LGBM_PARAMS = _load_tuned_lgbm_params()


def _lgbm_fit_predict(seed, categorical_columns):
    params = dict(TUNED_LGBM_PARAMS)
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
    "lightgbm_tuned": _lgbm_fit_predict,
    "catboost": _catboost_fit_predict,
    "xgboost": _xgboost_fit_predict,
}


def run_training(train_raw: pd.DataFrame = None, test_raw: pd.DataFrame = None) -> dict:
    if train_raw is None or test_raw is None:
        loaded_train, loaded_test = load_raw_data()
        train_raw = train_raw if train_raw is not None else loaded_train
        test_raw = test_raw if test_raw is not None else loaded_test

    train_df, test_df = build_variant_features(train_raw, test_raw)
    feature_columns, categorical_columns = get_feature_columns(train_df)

    X = train_df[feature_columns]
    y = train_df[config.TARGET]

    family_oof = {}
    family_models = {}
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

            if family_name == "lightgbm_tuned":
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
        "test_df": test_df,
    }


def save_artifacts(result: dict) -> None:
    joblib.dump(
        {
            "family_models": result["family_models"],
            "feature_columns": result["feature_columns"],
            "categorical_columns": result["categorical_columns"],
            "seeds": SEEDS,
            "tuned_lgbm_params": TUNED_LGBM_PARAMS,
        },
        PATHS.model_artifact,
    )

    metrics_payload = {
        "variant": VARIANT_NAME,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seeds": SEEDS,
        "n_splits": N_SPLITS,
        "families": list(MODEL_FAMILIES),
        "tuned_lgbm_params": TUNED_LGBM_PARAMS,
        "family_scores": result["family_scores"],
        "oof_scores": result["ensemble_scores"],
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


def run_prediction(test_df: pd.DataFrame, artifact: dict = None) -> pd.DataFrame:
    if artifact is None:
        artifact = joblib.load(PATHS.model_artifact)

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
    submission = run_prediction(result["test_df"], artifact={
        "family_models": result["family_models"],
        "feature_columns": result["feature_columns"],
        "categorical_columns": result["categorical_columns"],
    })
    save_submission(submission)
