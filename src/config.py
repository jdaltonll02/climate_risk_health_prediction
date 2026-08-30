"""Paths and constants shared across the pipeline.

Every experiment (the baseline, and each variant under src/variants/) gets its own subtree
under outputs/<variant_name>/{checkpoints,metrics,plots} via get_variant_paths(), so different
modeling strategies never clobber each other's artifacts. The flat module-level constants below
(MODEL_ARTIFACT_PATH, METRICS_PATH, ...) are just the "baseline" variant's paths, kept as
top-level names for backwards compatibility with src/train.py, src/predict.py, src/evaluate.py.
"""

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
SUBMISSION_DIR = ROOT_DIR / "submissions"
OUTPUT_DIR = ROOT_DIR / "outputs"

TRAIN_PATH = DATA_DIR / "Train.csv"
TEST_PATH = DATA_DIR / "Test.csv"
CLIMATE_FEATURES_PATH = DATA_DIR / "climate_features.csv"

ID_COL = "ID"
DATE_COL = "deathdate"
TARGET = "is_climate_sensitive"
TARGET_F1 = "TargetF1"
TARGET_RAUC = "TargetRAUC"

SEED = 42
N_SPLITS = 5
DECISION_THRESHOLD = 0.5  # fixed by competition rules, never tune this

SUBMISSION_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


@dataclass(frozen=True)
class VariantPaths:
    name: str
    root: Path
    checkpoint_dir: Path
    metrics_dir: Path
    plots_dir: Path
    model_artifact: Path
    fold_checkpoint_template: str
    metrics_json: Path
    oof_predictions: Path
    feature_importance: Path
    confusion_matrix_plot: Path
    feature_importance_plot: Path
    roc_curve_plot: Path
    pr_curve_plot: Path
    probability_distribution_plot: Path
    submission: Path


def get_variant_paths(name: str) -> VariantPaths:
    """Return (and create) the output layout for one experiment/variant, keyed by name."""
    root = OUTPUT_DIR / name
    checkpoint_dir = root / "checkpoints"
    metrics_dir = root / "metrics"
    plots_dir = root / "plots"
    for d in (checkpoint_dir, metrics_dir, plots_dir):
        d.mkdir(parents=True, exist_ok=True)

    return VariantPaths(
        name=name,
        root=root,
        checkpoint_dir=checkpoint_dir,
        metrics_dir=metrics_dir,
        plots_dir=plots_dir,
        model_artifact=checkpoint_dir / "model_bundle.joblib",
        fold_checkpoint_template=str(checkpoint_dir / "fold_{fold}.txt"),
        metrics_json=metrics_dir / "metrics.json",
        oof_predictions=metrics_dir / "oof_predictions.csv",
        feature_importance=metrics_dir / "feature_importance.csv",
        confusion_matrix_plot=plots_dir / "confusion_matrix.png",
        feature_importance_plot=plots_dir / "feature_importance.png",
        roc_curve_plot=plots_dir / "roc_curve.png",
        pr_curve_plot=plots_dir / "precision_recall_curve.png",
        probability_distribution_plot=plots_dir / "probability_distribution.png",
        submission=SUBMISSION_DIR / f"{name}_submission.csv",
    )


# --- baseline variant: kept as flat top-level constants for backwards compatibility ------------
_BASELINE = get_variant_paths("baseline")

CHECKPOINT_DIR = _BASELINE.checkpoint_dir
METRICS_DIR = _BASELINE.metrics_dir
PLOTS_DIR = _BASELINE.plots_dir

MODEL_ARTIFACT_PATH = _BASELINE.model_artifact
FOLD_CHECKPOINT_TEMPLATE = _BASELINE.fold_checkpoint_template
METRICS_PATH = _BASELINE.metrics_json
OOF_PREDICTIONS_PATH = _BASELINE.oof_predictions
FEATURE_IMPORTANCE_PATH = _BASELINE.feature_importance
CONFUSION_MATRIX_PLOT_PATH = _BASELINE.confusion_matrix_plot
FEATURE_IMPORTANCE_PLOT_PATH = _BASELINE.feature_importance_plot
ROC_CURVE_PLOT_PATH = _BASELINE.roc_curve_plot
PR_CURVE_PLOT_PATH = _BASELINE.pr_curve_plot
PROBABILITY_DISTRIBUTION_PLOT_PATH = _BASELINE.probability_distribution_plot
SUBMISSION_PATH = SUBMISSION_DIR / "lightgbm_submission.csv"  # baseline's historical filename

LGBM_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "n_estimators": 3000,
    "random_state": SEED,
    "n_jobs": -1,
    "verbose": -1,
}

EARLY_STOPPING_ROUNDS = 150
