"""Diagnostic plots for the training run: confusion matrix, feature importance, ROC/PR curves,
and the OOF probability distribution (useful since TargetF1 is always read off at a fixed 0.5
threshold, so how well the two classes separate around 0.5 matters more than raw AUC alone).

Every function draws onto a fresh figure, optionally saves it to disk, and returns the figure so
callers (CLI script or notebook) decide whether to show/close it.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from src.config import DECISION_THRESHOLD


def _savefig(fig, save_path):
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")


def plot_confusion_matrix(y_true, y_prob, save_path=None):
    y_pred = (np.asarray(y_prob) >= DECISION_THRESHOLD).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1]).plot(cmap="Blues", ax=ax)
    ax.set_title(f"Confusion Matrix (threshold = {DECISION_THRESHOLD})")
    _savefig(fig, save_path)
    return fig


def plot_feature_importance(feature_importance_df, top_n=20, save_path=None):
    top = feature_importance_df.head(top_n).sort_values("gain")
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top["feature"], top["gain"])
    ax.set_title(f"Top {top_n} Feature Importances (mean gain across folds)")
    ax.set_xlabel("Gain")
    fig.tight_layout()
    _savefig(fig, save_path)
    return fig


def plot_roc_curve(y_true, y_prob, save_path=None):
    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_predictions(y_true, y_prob, ax=ax, name="LightGBM (OOF)")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    ax.set_title("ROC Curve (OOF)")
    ax.legend()
    _savefig(fig, save_path)
    return fig


def plot_precision_recall_curve(y_true, y_prob, save_path=None):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(recall, precision, label=f"LightGBM (AP = {ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve (OOF)")
    ax.legend()
    _savefig(fig, save_path)
    return fig


def plot_roc_curve_comparison(y_true, oof_by_model: dict, save_path=None):
    """Overlay the ROC curve of several models (e.g. each ensemble member vs. the blend)."""
    fig, ax = plt.subplots(figsize=(6, 6))
    for name, y_prob in oof_by_model.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_value = np.trapezoid(tpr, fpr)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc_value:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison (OOF)")
    ax.legend()
    _savefig(fig, save_path)
    return fig


def plot_probability_distribution(y_true, y_prob, save_path=None):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(y_prob[y_true == 0], bins=30, alpha=0.6, label="Not climate-sensitive (0)", density=True)
    ax.hist(y_prob[y_true == 1], bins=30, alpha=0.6, label="Climate-sensitive (1)", density=True)
    ax.axvline(DECISION_THRESHOLD, color="black", linestyle="--", label=f"Decision threshold = {DECISION_THRESHOLD}")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Density")
    ax.set_title("OOF Predicted Probability Distribution by True Class")
    ax.legend()
    _savefig(fig, save_path)
    return fig
