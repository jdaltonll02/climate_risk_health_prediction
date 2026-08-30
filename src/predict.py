"""Score Test.csv with the fold models saved by src.train and write the submission file.

Usage:
    python -m src.predict
"""

import joblib
import numpy as np
import pandas as pd

from src import config
from src.data_loading import load_raw_data
from src.features import build_features


def run_prediction(test_raw: pd.DataFrame = None, artifact: dict = None) -> pd.DataFrame:
    if artifact is None:
        artifact = joblib.load(config.MODEL_ARTIFACT_PATH)
    if test_raw is None:
        _, test_raw = load_raw_data()

    test_df = build_features(test_raw)
    X_test = test_df[artifact["feature_columns"]]

    fold_preds = np.column_stack(
        [model.predict_proba(X_test)[:, 1] for model in artifact["fold_models"]]
    )
    test_proba = fold_preds.mean(axis=1)
    test_label = (test_proba >= config.DECISION_THRESHOLD).astype(int)

    submission = pd.DataFrame(
        {
            config.ID_COL: test_df[config.ID_COL],
            config.TARGET_F1: test_label,
            config.TARGET_RAUC: test_proba,
        }
    )
    return submission


def save_submission(submission: pd.DataFrame, path=None) -> None:
    path = path or config.SUBMISSION_PATH
    submission.to_csv(path, index=False)
    print(f"Saved submission to {path}")
    print(submission[config.TARGET_F1].value_counts(normalize=True))


if __name__ == "__main__":
    submission = run_prediction()
    save_submission(submission)
