"""Summarize every variant's OOF score into one table.

Reads outputs/<variant>/metrics/metrics.json for whichever variants have been run, and prints
(and returns) a table sorted by final score. Skips variants that haven't been run yet.

Usage:
    python -m src.compare_variants
"""

import json

import pandas as pd

from src import config

VARIANTS = [
    "baseline",
    "ensemble_bagging",
    "optuna_tuned",
    "target_encoding",
    "external_climate",
    "combined",
]


def _extract_scores(payload: dict) -> dict:
    # Different variants nest their headline OOF score under different keys.
    if "oof_scores" in payload:
        return payload["oof_scores"]
    if "ensemble_scores" in payload:
        return payload["ensemble_scores"]
    if "refit_oof_scores" in payload:
        return payload["refit_oof_scores"]
    raise KeyError(f"Don't know how to find OOF scores in metrics payload: {list(payload)}")


def compare_variants() -> pd.DataFrame:
    rows = []
    for name in VARIANTS:
        metrics_path = config.get_variant_paths(name).metrics_json
        if not metrics_path.exists():
            continue
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        scores = _extract_scores(payload)
        rows.append(
            {
                "variant": name,
                "f1": scores["f1"],
                "auc": scores["auc"],
                "final_score": scores["final_score"],
                "generated_at": payload.get("generated_at"),
            }
        )

    df = pd.DataFrame(rows).sort_values("final_score", ascending=False).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = compare_variants()
    if df.empty:
        print("No variants have been run yet.")
    else:
        print(df.to_string(index=False))
