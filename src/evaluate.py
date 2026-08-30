"""Re-report validation performance from a completed training run, without retraining.

Reloads outputs/metrics/oof_predictions.csv (written by src.train) and reprints the F1 /
ROC-AUC / final-score report plus re-renders the plots. Useful after tweaking src/plots.py, or
just to re-check the numbers without paying for another 5-fold LightGBM fit.

Usage:
    python -m src.evaluate

Note: this evaluates against the training set's out-of-fold predictions. Test.csv has no
is_climate_sensitive column, so there is nothing to score there directly — src.predict only
produces the submission file, not a metric.
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report

from src import config
from src.metrics import compute_scores
from src.plots import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_precision_recall_curve,
    plot_probability_distribution,
    plot_roc_curve,
)


def run_evaluation(oof_df: pd.DataFrame = None, feature_importance: pd.DataFrame = None) -> dict:
    if oof_df is None:
        if not config.OOF_PREDICTIONS_PATH.exists():
            raise FileNotFoundError(
                f"{config.OOF_PREDICTIONS_PATH} not found — run `python -m src.train` first."
            )
        oof_df = pd.read_csv(config.OOF_PREDICTIONS_PATH)
    if feature_importance is None and config.FEATURE_IMPORTANCE_PATH.exists():
        feature_importance = pd.read_csv(config.FEATURE_IMPORTANCE_PATH)

    y_true = oof_df["y_true"]
    oof_pred = oof_df["oof_pred"]

    scores = compute_scores(y_true.to_numpy(), oof_pred.to_numpy())
    y_pred_label = (oof_pred >= config.DECISION_THRESHOLD).astype(int)

    print(f"OOF F1:          {scores['f1']:.4f}")
    print(f"OOF ROC-AUC:     {scores['auc']:.4f}")
    print(f"OOF Final Score: {scores['final_score']:.4f}")
    print("\nClassification report (OOF, threshold = 0.5):")
    print(classification_report(y_true, y_pred_label, digits=3))

    plot_confusion_matrix(y_true, oof_pred, save_path=config.CONFUSION_MATRIX_PLOT_PATH)
    plot_roc_curve(y_true, oof_pred, save_path=config.ROC_CURVE_PLOT_PATH)
    plot_precision_recall_curve(y_true, oof_pred, save_path=config.PR_CURVE_PLOT_PATH)
    plot_probability_distribution(
        y_true, oof_pred, save_path=config.PROBABILITY_DISTRIBUTION_PLOT_PATH
    )
    if feature_importance is not None:
        plot_feature_importance(feature_importance, save_path=config.FEATURE_IMPORTANCE_PLOT_PATH)
    plt.close("all")

    print(f"\nRe-saved plots to {config.PLOTS_DIR}")
    return scores


if __name__ == "__main__":
    run_evaluation()
