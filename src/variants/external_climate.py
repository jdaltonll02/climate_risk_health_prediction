"""Variant 3: external climate enrichment via the Open-Meteo Historical Weather API.

Adds two ERA5-derived variables that are NOT in the competition's climate_features.csv -
2-metre relative humidity and 10-metre wind speed - as 7/30/90-day pre-death-date rolling
aggregates, fetched directly from https://archive-api.open-meteo.com/v1/archive (free, no API
key required). This targets the challenge's own invitation to enrich with public climate
datasets, using each record's own latitude/longitude/deathdate.

IMPLEMENTED BUT NOT YET RUN FOR REAL: the full fetch is one HTTP request per unique train+test ID
(~4176 requests). That was deliberately deferred until after Variants 1 and 2 were validated (see
project notes). A 5-row proof of concept confirming the fetch + aggregation logic is correct:

    python -m src.variants.external_climate --smoke-test

Populate the on-disk cache for real (slow - budget ~20-40 minutes, resumable if interrupted):

    python -m src.variants.external_climate --fetch

Train once the cache is fully populated for both Train.csv and Test.csv IDs:

    python -m src.variants.external_climate
"""

import argparse
import json
import time
from datetime import datetime, timedelta, timezone

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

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

VARIANT_NAME = "external_climate"
PATHS = config.get_variant_paths(VARIANT_NAME)

CACHE_PATH = PATHS.root / "open_meteo_cache.csv"
FAILED_IDS_PATH = PATHS.root / "open_meteo_failed_ids.txt"
API_URL = "https://archive-api.open-meteo.com/v1/archive"
LOOKBACK_DAYS = 90
REQUEST_SLEEP_SECONDS = 0.5  # be polite to the free, no-key API
FLUSH_EVERY = 25
MAX_ROW_RETRIES = 4
N_SPLITS = config.N_SPLITS
EARLY_STOPPING_ROUNDS = config.EARLY_STOPPING_ROUNDS

NEW_FEATURE_COLUMNS = [
    "rh_mean_7d", "rh_mean_30d", "rh_mean_90d",
    "wind_max_7d", "wind_max_30d", "wind_max_90d",
]


def _make_session() -> requests.Session:
    """A session that automatically retries transient connection resets / 429s / 5xxs."""
    session = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


_SESSION = _make_session()


def _fetch_one(id_, lat, lon, deathdate: pd.Timestamp, session: requests.Session = None) -> dict:
    """One API call: pull LOOKBACK_DAYS of daily humidity/wind before deathdate, then roll it up."""
    session = session or _SESSION
    end_date = deathdate - timedelta(days=1)
    start_date = end_date - timedelta(days=LOOKBACK_DAYS - 1)

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "daily": "relative_humidity_2m_mean,wind_speed_10m_max",
        "timezone": "UTC",
    }
    response = session.get(API_URL, params=params, timeout=30)
    response.raise_for_status()
    daily = response.json()["daily"]

    rh = np.array(daily["relative_humidity_2m_mean"], dtype=float)
    wind = np.array(daily["wind_speed_10m_max"], dtype=float)
    # API returns oldest-to-newest; the last N entries are the N days closest to deathdate.
    return {
        config.ID_COL: id_,
        "rh_mean_7d": np.nanmean(rh[-7:]),
        "rh_mean_30d": np.nanmean(rh[-30:]),
        "rh_mean_90d": np.nanmean(rh[-90:]),
        "wind_max_7d": np.nanmax(wind[-7:]),
        "wind_max_30d": np.nanmax(wind[-30:]),
        "wind_max_90d": np.nanmax(wind[-90:]),
    }


def fetch_all(
    df: pd.DataFrame,
    cache_path=CACHE_PATH,
    limit=None,
    sleep_s=REQUEST_SLEEP_SECONDS,
    flush_every=FLUSH_EVERY,
) -> pd.DataFrame:
    """Populate (and resume) the on-disk cache of fetched rows, keyed by ID.

    Transient network errors (connection resets, timeouts, 429/5xx) are retried per-row with
    backoff; a row that still fails after MAX_ROW_RETRIES is logged to FAILED_IDS_PATH and
    skipped rather than crashing the whole run — rerun fetch_all afterwards to retry just the
    still-missing IDs (already-cached rows are never re-fetched).
    """
    already = pd.read_csv(cache_path)[config.ID_COL].tolist() if cache_path.exists() else []
    todo = df[~df[config.ID_COL].isin(already)]
    if limit is not None:
        todo = todo.head(limit)

    print(f"Fetching {len(todo)} rows ({len(already)} already cached)...")
    rows = []
    failed_ids = []

    def _flush():
        if rows:
            pd.DataFrame(rows).to_csv(
                cache_path, mode="a", header=not cache_path.exists(), index=False
            )
            rows.clear()

    for i, row in enumerate(todo.itertuples(index=False)):
        deathdate = pd.to_datetime(getattr(row, config.DATE_COL))
        id_ = getattr(row, config.ID_COL)

        record = None
        for attempt in range(MAX_ROW_RETRIES):
            try:
                record = _fetch_one(id_, row.latitude, row.longitude, deathdate)
                break
            except (requests.exceptions.RequestException, KeyError) as e:
                wait = sleep_s * (2**attempt)
                print(f"  [{id_}] attempt {attempt + 1}/{MAX_ROW_RETRIES} failed ({e}); retrying in {wait:.1f}s")
                time.sleep(wait)

        if record is None:
            print(f"  [{id_}] giving up after {MAX_ROW_RETRIES} attempts — skipping")
            failed_ids.append(id_)
        else:
            rows.append(record)

        if (i + 1) % flush_every == 0:
            print(f"  {i + 1}/{len(todo)} processed ({len(failed_ids)} failed so far)")
            _flush()
        time.sleep(sleep_s)

    _flush()

    if failed_ids:
        with open(FAILED_IDS_PATH, "a", encoding="utf-8") as f:
            f.write("\n".join(failed_ids) + "\n")
        print(f"{len(failed_ids)} IDs failed and were logged to {FAILED_IDS_PATH} — rerun to retry them.")

    return pd.read_csv(cache_path)


def build_variant_features(train_raw: pd.DataFrame, test_raw: pd.DataFrame, cache_path=CACHE_PATH):
    if not cache_path.exists():
        raise FileNotFoundError(
            f"{cache_path} not found — run `python -m src.variants.external_climate --fetch` first "
            "to populate the Open-Meteo cache."
        )
    cache = pd.read_csv(cache_path).drop_duplicates(subset=config.ID_COL)

    train_df = build_features(train_raw).merge(cache, on=config.ID_COL, how="left")
    test_df = build_features(test_raw).merge(cache, on=config.ID_COL, how="left")

    missing_train = train_df[NEW_FEATURE_COLUMNS].isna().any(axis=1).sum()
    missing_test = test_df[NEW_FEATURE_COLUMNS].isna().any(axis=1).sum()
    if missing_train or missing_test:
        print(
            f"Warning: {missing_train} train / {missing_test} test rows missing external "
            "features (cache incomplete) — filling with the training mean."
        )
        fill_values = train_df[NEW_FEATURE_COLUMNS].mean()
        train_df[NEW_FEATURE_COLUMNS] = train_df[NEW_FEATURE_COLUMNS].fillna(fill_values)
        test_df[NEW_FEATURE_COLUMNS] = test_df[NEW_FEATURE_COLUMNS].fillna(fill_values)

    return train_df, test_df


def _fit_predict_factory(categorical_columns):
    def fit_predict(X_train, y_train, X_val, y_val):
        model = lgb.LGBMClassifier(**config.LGBM_PARAMS)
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


def run_training(train_raw: pd.DataFrame = None, test_raw: pd.DataFrame = None) -> dict:
    if train_raw is None or test_raw is None:
        loaded_train, loaded_test = load_raw_data()
        train_raw = train_raw if train_raw is not None else loaded_train
        test_raw = test_raw if test_raw is not None else loaded_test

    train_df, test_df = build_variant_features(train_raw, test_raw)
    feature_columns, categorical_columns = get_feature_columns(train_df)

    X = train_df[feature_columns]
    y = train_df[config.TARGET]

    fit_predict_fn = _fit_predict_factory(categorical_columns)
    oof_pred, fold_models, _ = run_kfold(fit_predict_fn, X, y, n_splits=N_SPLITS, seed=config.SEED)
    oof_scores = compute_scores(y.to_numpy(), oof_pred)
    print(
        f"OOF | F1={oof_scores['f1']:.4f} AUC={oof_scores['auc']:.4f} "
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
        "fold_models": fold_models,
        "feature_columns": feature_columns,
        "categorical_columns": categorical_columns,
        "oof_pred": oof_pred,
        "oof_scores": oof_scores,
        "feature_importance": feature_importance,
        "train_ids": train_df[config.ID_COL],
        "y_true": y,
        "test_df": test_df,
    }


def save_artifacts(result: dict) -> None:
    joblib.dump(
        {
            "fold_models": result["fold_models"],
            "feature_columns": result["feature_columns"],
            "categorical_columns": result["categorical_columns"],
        },
        PATHS.model_artifact,
    )
    for fold, model in enumerate(result["fold_models"]):
        model.booster_.save_model(PATHS.fold_checkpoint_template.format(fold=fold + 1))

    metrics_payload = {
        "variant": VARIANT_NAME,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_splits": N_SPLITS,
        "new_feature_columns": NEW_FEATURE_COLUMNS,
        "oof_scores": result["oof_scores"],
    }
    with open(PATHS.metrics_json, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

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
    plt.close("all")

    print(f"\nSaved model checkpoints to {PATHS.checkpoint_dir}")
    print(f"Saved metrics to {PATHS.metrics_dir}")
    print(f"Saved plots to {PATHS.plots_dir}")


def run_prediction(test_df: pd.DataFrame, artifact: dict = None) -> pd.DataFrame:
    if artifact is None:
        artifact = joblib.load(PATHS.model_artifact)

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


def _smoke_test():
    train_raw, test_raw = load_raw_data()
    sample = train_raw.head(5)
    for row in sample.itertuples(index=False):
        deathdate = pd.to_datetime(getattr(row, config.DATE_COL))
        result = _fetch_one(getattr(row, config.ID_COL), row.latitude, row.longitude, deathdate)
        print(result)
        time.sleep(REQUEST_SLEEP_SECONDS)
    print("\nSmoke test OK — fetch + rollup logic works. Cache file NOT written.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true", help="Fetch 5 rows, print, exit.")
    parser.add_argument("--fetch", action="store_true", help="Populate the full on-disk cache.")
    args = parser.parse_args()

    if args.smoke_test:
        _smoke_test()
    elif args.fetch:
        train_raw, test_raw = load_raw_data()
        all_ids = pd.concat(
            [
                train_raw[[config.ID_COL, config.DATE_COL, "latitude", "longitude"]],
                test_raw[[config.ID_COL, config.DATE_COL, "latitude", "longitude"]],
            ],
            ignore_index=True,
        )
        fetch_all(all_ids)
    else:
        result = run_training()
        save_artifacts(result)
        submission = run_prediction(result["test_df"], artifact={
            "fold_models": result["fold_models"],
            "feature_columns": result["feature_columns"],
            "categorical_columns": result["categorical_columns"],
        })
        save_submission(submission)
