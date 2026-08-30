# Climate-Linked Mortality Prediction

A supervised ML pipeline for the Zindi challenge *"Can you detect climate-linked patterns in
mortality data?"* — predicting whether a recorded death falls into a climate-sensitive category
from demographic, geographic, and climate data (ERA5, CHIRPS, MODIS NDVI, SRTM).

The official metric is a weighted blend of two components, both required in the submission:

```
Final Score = 0.60 * F1-Score + 0.40 * ROC-AUC
```

`TargetF1` (the binary prediction) is **always** read off at a fixed 0.5 probability threshold —
threshold tuning is against the rules — while `TargetRAUC` is the raw predicted probability.

## Quick start

```bash
pip install -r requirements.txt

# Baseline: single LightGBM, 5-fold CV
python -m src.train        # trains + cross-validates, saves to outputs/baseline/
python -m src.evaluate      # re-prints/re-plots the OOF report without retraining
python -m src.predict       # scores Test.csv -> submissions/lightgbm_submission.csv

# Variants (see docs/methodology.md for what each one does)
python -m src.variants.ensemble_bagging
python -m src.variants.optuna_tuned
python -m src.variants.target_encoding
python -m src.variants.combined
python -m src.variants.external_climate --fetch   # populate the external-data cache first (slow)
python -m src.variants.external_climate           # then train

# Compare every variant that's been run so far
python -m src.compare_variants
```

## Results so far

| Variant | OOF Final | LB Final | LB AUC | LB F1 |
|---|---|---|---|---|
| Baseline (single LightGBM) | 0.799 | 0.8147 | 0.8309 | 0.8040 |
| Target encoding (district) | 0.803 | 0.8208 | 0.8298 | 0.8148 |
| Ensemble + multi-seed bagging | 0.819 | 0.8234 | 0.8321 | 0.8176 |
| Optuna-tuned LightGBM | 0.813 | 0.8239 | 0.8359 | 0.8159 |
| **Combined (tuned + ensemble + encoding)** | 0.819 | **0.8243** | 0.8326 | **0.8188** |
| External climate (Open-Meteo) | — | pending | — | — |

See [`docs/methodology.md`](docs/methodology.md) for what each variant actually does and why, and
[`docs/architecture.md`](docs/architecture.md) for how the code is organized.

## Project layout

```
data/                 competition CSVs (Train/Test/climate_features + data dictionaries)
src/                  all pipeline code — see docs/architecture.md
notebooks/            notebooks that call into src/, they don't reimplement its logic
outputs/<variant>/    generated: checkpoints, metrics, plots — gitignored, regenerate by rerunning
submissions/          generated: one CSV per variant, in the competition's required format
docs/                 architecture and methodology writeups
```

`outputs/` is gitignored because everything in it is produced by running the `src` scripts — see
the Quick start above to regenerate any of it.
