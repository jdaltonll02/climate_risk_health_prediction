"""The official competition metric: 0.60 * F1 + 0.40 * ROC-AUC, threshold fixed at 0.5."""

from sklearn.metrics import f1_score, roc_auc_score

from src.config import DECISION_THRESHOLD

F1_WEIGHT = 0.60
AUC_WEIGHT = 0.40


def compute_scores(y_true, y_prob) -> dict:
    y_pred = (y_prob >= DECISION_THRESHOLD).astype(int)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    final = F1_WEIGHT * f1 + AUC_WEIGHT * auc
    return {"f1": f1, "auc": auc, "final_score": final}
