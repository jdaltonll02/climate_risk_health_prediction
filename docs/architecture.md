# Code structure

## Design principle: shared core, independent variants

There is one feature-engineering module and one CV engine, shared by everything. Each modeling
*strategy* (baseline, ensembling, hyperparameter tuning, ...) lives in its own file under
`src/variants/` and owns its own output directory, so strategies can be run, compared, and thrown
away independently without ever touching each other's results. See
[`methodology.md`](methodology.md) for what each strategy actually does; this document is about
how the code is wired together.

## Module map

```
src/
├── config.py              paths, constants, LightGBM defaults, get_variant_paths()
├── data_loading.py         load_raw_data() — merges Train/Test.csv with climate_features.csv
├── features.py             build_features(), get_feature_columns() — the baseline feature set
├── target_encoding.py      fit_kfold_target_encoding() — leakage-safe K-fold target encoding
├── cv.py                   run_kfold() — the one stratified-K-fold engine every variant uses
├── metrics.py              compute_scores() — the official 0.60*F1 + 0.40*AUC metric
├── plots.py                every diagnostic plot (confusion matrix, ROC, PR, ...)
├── train.py                baseline: trains + evaluates, saves to outputs/baseline/
├── evaluate.py             re-reports the baseline's saved OOF predictions, no retraining
├── predict.py               baseline: scores Test.csv -> submissions/lightgbm_submission.csv
├── compare_variants.py      prints every run variant's OOF score, sorted
└── variants/
    ├── ensemble_bagging.py  Variant 1
    ├── optuna_tuned.py      Variant 2
    ├── external_climate.py  Variant 3
    ├── target_encoding.py   Variant 4
    └── combined.py          Variant 5
```

## The shared core

**`config.py`** holds every path and constant. The interesting piece is
`get_variant_paths(name)`:

```python
paths = config.get_variant_paths("ensemble_bagging")
# -> outputs/ensemble_bagging/checkpoints/, .../metrics/, .../plots/
# -> paths.model_artifact, paths.metrics_json, paths.roc_curve_plot, ...
# -> submissions/ensemble_bagging_submission.csv
```

It creates the directory tree on call and returns a `VariantPaths` dataclass with every path a
variant needs. The baseline's flat module-level constants (`config.MODEL_ARTIFACT_PATH`,
`config.METRICS_PATH`, ...) are just `get_variant_paths("baseline")`'s fields, kept as top-level
names so `train.py`/`predict.py`/`evaluate.py` don't need to know the variant system exists.

**`features.py`** builds the full engineered feature set (temporal lag ratios, demographic x
climate interactions, geographic/topography, cyclical seasonality — see methodology.md) from the
merged raw data. Every variant except `target_encoding` and `combined` (which call
`src.variants.target_encoding.build_variant_features`, itself built on top of `build_features`)
and `external_climate` (which merges in its own extra columns) uses this directly. Nothing
variant-specific lives here.

**`cv.py`** is deliberately tiny:

```python
def run_kfold(fit_predict_fn, X, y, n_splits=5, seed=42):
    """fit_predict_fn(X_train, y_train, X_val, y_val) -> (fitted_model, val_proba)"""
    # ... splits, calls fit_predict_fn per fold, returns (oof_pred, fold_models, fold_val_indices)
```

It owns fold splitting and out-of-fold bookkeeping only. Each variant supplies its own
`fit_predict_fn` closure because LightGBM/CatBoost/XGBoost each have different `.fit()` signatures
for categorical columns and early stopping — abstracting that away would have made the code
harder to read for no real gain, so `cv.py` doesn't try.

**`metrics.py`** and **`plots.py`** are pure functions of `(y_true, y_prob)` — no variant ever
needs to modify them, only call them.

## The variant pattern

Every file in `src/variants/` (and `src/train.py` for the baseline) follows the same four-function
shape:

```python
def run_training(train_raw=None, ...) -> dict:      # builds features, cross-validates, returns
                                                     # everything save_artifacts/run_prediction need
def save_artifacts(result: dict) -> None:           # writes checkpoints/metrics.json/plots
def run_prediction(test_raw, artifact=None) -> pd.DataFrame:  # scores Test.csv
def save_submission(submission, path=None) -> None: # writes the competition-format CSV

if __name__ == "__main__":
    ...  # so `python -m src.variants.<name>` just works end-to-end
```

`run_training()` never touches disk — it returns a dict of in-memory results (models, OOF
predictions, scores, feature importances). `save_artifacts()` is the only place that writes to
`outputs/<variant>/`. This split is what lets notebooks call `run_training()` once and then
inspect the returned dict directly, without round-tripping through disk.

### Why variants don't share a training loop

`train.py`'s baseline loop and each variant's loop look similar but are not unified behind one
"generic trainer" — a single LightGBM model (`train.py`, `target_encoding.py`,
`external_climate.py`) needs simple fold bookkeeping; a 3-seed x 3-model-family bagged ensemble
(`ensemble_bagging.py`, `combined.py`) needs nested seed/family loops and a blending step; the
Optuna variant needs an inner objective function on top of the same fold loop. Forcing all three
shapes through one abstraction would have added a layer of indirection for three call sites. What
*is* shared — the fold-splitting mechanics (`cv.py`), the feature set (`features.py`), the metric
(`metrics.py`), the plots (`plots.py`) — is factored out; what differs is left as plain,
readable duplication.

## `src/compare_variants.py`

Reads `outputs/<variant>/metrics/metrics.json` for every variant in its `VARIANTS` list, skips
ones that haven't been run yet, and prints a table sorted by Final Score. Add a new variant's name
to that list when you add a new `src/variants/*.py` module.

## Notebooks

`notebooks/lightgbm_pipeline_notebook.ipynb` and `notebooks/variants_notebook.ipynb` both *call*
`src` — they import `run_training`/`save_artifacts`/`run_prediction` and display the results
(plots, tables) inline. Neither notebook reimplements any pipeline logic; if you find yourself
copy-pasting code from a notebook cell into a bug report, the fix almost certainly belongs in
`src/`, not the notebook.
