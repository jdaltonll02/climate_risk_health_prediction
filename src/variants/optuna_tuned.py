"""Variant 2: Optuna-tuned LightGBM.

Same feature set and model family as the baseline — this variant only changes the hyperparameter
search. Optuna's TPE sampler searches num_leaves/learning_rate/min_child_samples/feature_fraction/
bagging_fraction/bagging_freq/reg_alpha/reg_lambda, maximizing the competition's own Final Score
(0.60*F1 + 0.40*AUC at the fixed 0.5 threshold) via a single stratified 5-fold CV per trial. The
best trial's params are then used for the standard 5-fold refit, saved the same way as every
other variant.

Usage:
    python -m src.variants.optuna_tuned
"""

import json
import warnings
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import optuna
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

VARIANT_NAME = "optuna_tuned"
PATHS = config.get_variant_paths(VARIANT_NAME)

N_TRIALS = 60
N_SPLITS = config.N_SPLITS
EARLY_STOPPING_ROUNDS = config.EARLY_STOPPING_ROUNDS

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _make_fit_predict(params, categorical_columns):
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


def _suggest_params(trial):
    params = dict(config.LGBM_PARAMS)
    params.update(
        {
            "num_leaves": trial.suggest_int("num_leaves", 7, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "bagging_freq": trial.suggest_int("bagging_freq", 1, 7),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    )
    return params


def _objective(trial, X, y, categorical_columns):
    params = _suggest_params(trial)
    fit_predict_fn = _make_fit_predict(params, categorical_columns)
    oof_pred, _, _ = run_kfold(fit_predict_fn, X, y, n_splits=N_SPLITS, seed=config.SEED)
    scores = compute_scores(y.to_numpy(), oof_pred)
    trial.set_user_attr("f1", scores["f1"])
    trial.set_user_attr("auc", scores["auc"])
    return scores["final_score"]


def run_training(train_raw: pd.DataFrame = None, n_trials: int = N_TRIALS) -> dict:
    if train_raw is None:
        train_raw, _ = load_raw_data()

    train_df = build_features(train_raw)
    feature_columns, categorical_columns = get_feature_columns(train_df)

    X = train_df[feature_columns]
    y = train_df[config.TARGET]

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=config.SEED)
    )
    study.optimize(
        lambda trial: _objective(trial, X, y, categorical_columns),
        n_trials=n_trials,
        show_progress_bar=False,
    )

    best_params = dict(config.LGBM_PARAMS)
    best_params.update(study.best_params)
    print(f"Best trial #{study.best_trial.number}: Final={study.best_value:.4f} params={study.best_params}")

    # Final refit with the best params, same shape as the baseline's 5-fold training loop.
    fit_predict_fn = _make_fit_predict(best_params, categorical_columns)
    oof_pred, fold_models, _ = run_kfold(fit_predict_fn, X, y, n_splits=N_SPLITS, seed=config.SEED)
    oof_scores = compute_scores(y.to_numpy(), oof_pred)
    print(
        f"Refit OOF | F1={oof_scores['f1']:.4f} AUC={oof_scores['auc']:.4f} "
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
        "study": study,
        "best_params": best_params,
        "fold_models": fold_models,
        "feature_columns": feature_columns,
        "categorical_columns": categorical_columns,
        "oof_pred": oof_pred,
        "oof_scores": oof_scores,
        "feature_importance": feature_importance,
        "train_ids": train_df[config.ID_COL],
        "y_true": y,
    }


def save_artifacts(result: dict) -> None:
    joblib.dump(
        {
            "fold_models": result["fold_models"],
            "feature_columns": result["feature_columns"],
            "categorical_columns": result["categorical_columns"],
            "best_params": result["best_params"],
        },
        PATHS.model_artifact,
    )
    for fold, model in enumerate(result["fold_models"]):
        model.booster_.save_model(PATHS.fold_checkpoint_template.format(fold=fold + 1))

    study = result["study"]
    metrics_payload = {
        "variant": VARIANT_NAME,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_trials": len(study.trials),
        "n_splits": N_SPLITS,
        "best_trial": study.best_trial.number,
        "best_params": result["best_params"],
        "best_trial_metrics": {
            "f1": study.best_trial.user_attrs.get("f1"),
            "auc": study.best_trial.user_attrs.get("auc"),
            "final_score": study.best_value,
        },
        "refit_oof_scores": result["oof_scores"],
    }
    with open(PATHS.metrics_json, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    study.trials_dataframe().to_csv(PATHS.metrics_dir / "optuna_trials.csv", index=False)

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

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            import optuna.visualization.matplotlib as optuna_mpl

            optuna_mpl.plot_optimization_history(study)
            plt.tight_layout()
            plt.savefig(PATHS.plots_dir / "optuna_optimization_history.png", dpi=150, bbox_inches="tight")
            plt.close("all")

            optuna_mpl.plot_param_importances(study)
            plt.tight_layout()
            plt.savefig(PATHS.plots_dir / "optuna_param_importances.png", dpi=150, bbox_inches="tight")
            plt.close("all")
        except Exception as e:  # pragma: no cover - purely diagnostic extra plots
            print(f"(skipped optuna visualization plots: {e})")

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
    submission = run_prediction(artifact={
        "fold_models": result["fold_models"],
        "feature_columns": result["feature_columns"],
        "categorical_columns": result["categorical_columns"],
    })
    save_submission(submission)
