# Methodology

## The feature set (Ohashi et al. 2023 lagged-exposure approach)

Thermal stress and rainfall anomalies affect mortality with a *lag* — cumulative exposure over
the preceding days/weeks matters more than the weather on the day of death. `src/features.py`
builds four feature groups on top of the raw challenge data and the provided
`climate_features.csv` (ERA5-Land, CHIRPS, MODIS NDVI, SRTM):

1. **Temporal lag aggregations (7/30/90-day).** The provided rolling `tavg`/`tmax`/`tmin`,
   `hot_days_30d`, `rain_sum_*`, `rain_days_30d`, `ndvi_30d`/`90d` columns, plus derived ratios:
   `heat_surge_30d` (`tmax_30d - tavg_30d`), `tavg_trend_short_long` (`tavg_7d - tavg_90d`),
   `rain_intensity_30d`, `dry_days_30d` (a monthly-count proxy, not a true run-length — see
   Variant 3), `rain_ratio_short_long`, `rain_trend_90d`, `ndvi_change`.
2. **Demographic x climate interaction.** An `age_group` band (pediatric/child/adult/elderly) and
   `age_heat_interaction = age * (tmax_30d - tavg_30d)`, `age_hot_days_interaction = age *
   hot_days_30d`. `age` turns out to be the single strongest predictor in every variant (median
   age 1 for climate-sensitive deaths vs. 46 for non-climate-sensitive) — plausible given
   under-5 mortality from malaria/diarrheal disease is often climate-linked.
3. **Geographic / topography.** `elevation`, `slope`, `latitude`/`longitude`, and a coarse
   `district` parsed out of the free-text `location` field. The raw `location` string has almost
   no ID overlap between train and test (39 vs. 11 distinct locations, only 1 shared) so it's
   dropped in favor of `district`, which has better overlap (3 of 6 districts shared).
4. **Seasonality / calendar.** Cyclical `sin`/`cos` encodings of day-of-year and month, plus a
   linear `year_trend`, to separate background seasonality from a genuine climate anomaly.

This feature set is shared by every variant below except where noted.

## Why a variant system

The baseline (single LightGBM, this feature set, 5-fold CV) scored **0.799 OOF / 0.8147 LB**
against a competition leader at 0.87. Rather than iterating on one model in place, each idea for
closing that gap became its own variant under `src/variants/`, independently runnable and
comparable via `src/compare_variants.py`. Results below are OOF (out-of-fold, from this repo's
own cross-validation) and LB (the actual Zindi public leaderboard score).

| Variant | OOF Final | LB Final | LB AUC | LB F1 |
|---|---|---|---|---|
| Baseline | 0.799 | 0.8147 | 0.8309 | 0.8040 |
| Variant 4: target encoding | 0.803 | 0.8208 | 0.8298 | 0.8148 |
| Variant 1: ensemble + bagging | 0.819 | 0.8234 | 0.8321 | 0.8176 |
| Variant 2: Optuna-tuned | 0.813 | 0.8239 | 0.8359 | 0.8159 |
| Variant 5: combined | 0.819 | 0.8243 | 0.8326 | 0.8188 |
| Variant 3: external climate | — | pending | — | — |

All four tested variants beat the baseline on **both** OOF and LB, in the same order of
magnitude — good evidence the CV setup is trustworthy and not just overfitting the training data.

## Variant 1 — Ensemble + multi-seed bagging (`src/variants/ensemble_bagging.py`)

**Idea:** average many independently-fit models to cancel out fold-to-fold variance. The
baseline's best boosting round ranged from 3 to 30 across its 5 folds — a sign the validation
signal is noisy on a dataset this small (3,146 training rows).

**What it does:** three model families — LightGBM, CatBoost, XGBoost — each cross-validated
independently across 3 random seeds x 5 stratified folds (15 fits/family, 45 total). A family's
OOF/test prediction is the mean across its 3 seeds (bagging); the final prediction is the mean
across the 3 families (ensembling). Same feature set as the baseline throughout — only the
modeling strategy changed.

**Result:** the biggest lift of any single variant (+0.020 OOF, +0.009 LB). It also fixed a
calibration problem: the baseline predicted 96.9% positive at the fixed 0.5 threshold (its
probabilities were compressed above 0.5 for most rows, even true negatives); the ensemble brought
that down to 80.3%, meaning its blended probabilities separate much more cleanly around the
threshold that `TargetF1` is actually scored at.

## Variant 2 — Optuna-tuned LightGBM (`src/variants/optuna_tuned.py`)

**Idea:** the baseline's LightGBM hyperparameters were hand-picked, not searched.

**What it does:** a 60-trial Optuna TPE search over `num_leaves`, `learning_rate`,
`min_child_samples`, `feature_fraction`, `bagging_fraction`, `bagging_freq`, `reg_alpha`,
`reg_lambda`, maximizing the competition's own Final Score via a 5-fold CV per trial. The best
trial's params are then refit once, same shape as the baseline.

**Result:** `feature_fraction` (per-tree column subsampling) was by far the most important
hyperparameter found (importance 0.50, next-highest `learning_rate` at 0.11) — consistent with
Variant 1's finding that decorrelating trees matters more here than any single depth/leaf
setting. +0.014 OOF, +0.009 LB, best single-model AUC of any variant (0.8359 LB).

## Variant 3 — External climate enrichment (`src/variants/external_climate.py`)

**Idea:** the challenge explicitly invites enriching with public climate/environmental data
beyond what's provided. `climate_features.csv` has temperature, rainfall, and NDVI lags, but not
humidity or wind — both plausible mortality-relevant variables (heat stress interacts with
humidity; respiratory/dust-related risk with wind).

**What it does:** fetches 2m relative humidity and 10m wind speed from the free, no-API-key
[Open-Meteo Historical Weather API](https://archive-api.open-meteo.com/v1/archive) (ERA5-derived),
one HTTP request per unique train+test ID (~4,176 requests), rolling each up into 7/30/90-day
means/maxima preceding the death date. Requests go through a `requests.Session` with automatic
retry/backoff (`urllib3.Retry`, 5 retries, exponential backoff) after an early run hit a
transient connection reset; failed IDs after retries are logged to `open_meteo_failed_ids.txt`
and skipped rather than crashing the whole fetch, so the cache always makes forward progress.

**Status:** implemented and correctness-checked (`--smoke-test` fetches 5 rows without touching
the cache); the full fetch was deliberately run *after* Variants 1/2/4/5, per the project's own
sequencing decision to validate cheaper ideas first. See the README for the exact commands.

## Variant 4 — CV-safe target encoding (`src/variants/target_encoding.py`)

**Idea:** LightGBM's native categorical splits on `district` can only threshold a handful of the
sparser categories at a time. A direct numeric encoding of "how climate-sensitive is this
district historically" might let the model use that signal more directly.

**What it does:** adds `district_target_enc`, computed via `src/target_encoding.py`'s K-fold
target encoding — each row's own label is never used to compute its own encoded value (the
encoding for a row always comes from a fold that excludes it), so this is leakage-safe by
construction, not by discipline. Smoothing (`smoothing=20`) shrinks sparse districts toward the
global mean. Same LightGBM model and CV shape as the baseline otherwise.

**Result:** smallest lift of the four (+0.004 OOF, +0.006 LB) — expected, since a quick check
showed district base rates only span 0.64–0.70 (`Bugweri` lowest, `Entebbe City` highest), a
narrow range for a single feature to exploit.

## Variant 5 — Combined (`src/variants/combined.py`)

**Idea:** Variants 1 and 2 were near-tied on the leaderboard (0.8234 vs. 0.8239) and Variant 4
helped independently — stack all three.

**What it does:** Variant 1's ensemble structure (3 seeds x 3 model families), but the LightGBM
family uses Variant 2's Optuna-found hyperparameters (loaded from
`outputs/optuna_tuned/metrics/metrics.json`, not re-searched) instead of the baseline defaults,
and trains on Variant 4's target-encoded feature set.

**Result:** OOF was essentially flat vs. plain ensembling (0.8193 vs. 0.8191) — a useful negative
finding: tuning and target encoding were largely *redundant* with what bagging/ensembling already
fixed, not additive. On the leaderboard it edged out every other variant (0.8243), driven by the
best F1 of any variant (0.8188) rather than the best AUC (Optuna-tuned still leads AUC at 0.8359)
— since F1 carries 60% of the weighted score, that was enough for a (small, likely
noise-adjacent) lead. Treat Variant 5 as "tied for best" with Variants 1 and 2, not a clear winner.

## What didn't make the cut

Tested against the OOF final score before settling on the baseline's plain LightGBM config:

- **Class rebalancing** (`is_unbalance=True`, `scale_pos_weight` at several values) — none beat
  the unweighted default.
- **Probability calibration** (Platt/isotonic via `CalibratedClassifierCV`) — splitting off a
  calibration holdout cost more in reduced training data than it gained in calibration quality.
- **A manual hyperparameter grid** (num_leaves/learning_rate/regularization) — the baseline's
  hand-picked defaults beat every combination tried, before Optuna's larger search (Variant 2)
  eventually found a better one.

## Next steps

- Finish Variant 3's training once the external-data cache is fully populated, and see whether
  humidity/wind add anything beyond the existing temperature/rainfall/NDVI lags.
- The `dry_days_30d` feature is a monthly rainy-day *count*, not a true consecutive dry-spell
  *run-length* — recovering the latter needs daily (not monthly-aggregated) CHIRPS data.
- District-level population or health-facility density, if a public source can be found, might
  give `district` more signal than its current 0.64–0.70 base-rate spread supports.
