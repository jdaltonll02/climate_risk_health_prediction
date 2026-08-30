"""Feature engineering following the Ohashi et al. (2023) lagged-exposure methodology.

Four feature groups are built on top of the merged Train/Test + climate_features data:

1. Temporal lag aggregations   - the 7/30/90-day rolling thermal, rainfall and NDVI
                                  columns already provided by climate_features.csv, plus
                                  derived heat-surge / rain-intensity / spell-proxy ratios.
2. Demographic x climate        - age bands and an age x heat-anomaly interaction term.
3. Spatial / topography         - elevation, slope, coordinates, and a coarse district
                                  extracted from the free-text location field.
4. Seasonality / calendar       - cyclical (sin/cos) day-of-year and month encodings plus
                                  a linear year trend, so the model can separate background
                                  seasonality from a true climate-driven anomaly.
"""

import numpy as np
import pandas as pd

from src import config

EPS = 1e-3


def _extract_district(location: str) -> str:
    """Pull the coarse district/sub-region out of a 'place, district, ..., Uganda' string."""
    parts = [p.strip() for p in str(location).split(",")]
    if len(parts) >= 2:
        return parts[-2]
    return parts[0]


def _age_group(age: float) -> str:
    if age < 5:
        return "pediatric"
    if age < 15:
        return "child"
    if age < 60:
        return "adult"
    return "elderly"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with engineered features added. Safe to call on train or test."""
    out = df.copy()
    out[config.DATE_COL] = pd.to_datetime(out[config.DATE_COL], errors="coerce")

    # --- Seasonality / calendar -------------------------------------------------
    day_of_year = out[config.DATE_COL].dt.dayofyear
    out["month"] = out[config.DATE_COL].dt.month
    out["year"] = out[config.DATE_COL].dt.year
    out["year_trend"] = out["year"] - out["year"].min()
    out["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)

    # --- Current-day thermal stress (acute, non-lagged) -------------------------
    out["temperature_range"] = out["max_temperature"] - out["min_temperature"]

    # --- Cumulative thermal stress (lagged) --------------------------------------
    out["heat_surge_30d"] = out["tmax_30d"] - out["tavg_30d"]
    out["cold_surge_30d"] = out["tavg_30d"] - out["tmin_30d"]
    out["tavg_trend_short_long"] = out["tavg_7d"] - out["tavg_90d"]

    # --- Precipitation lags: intensity and dry/wet spell proxies -----------------
    out["rain_intensity_30d"] = out["rain_sum_30d"] / (out["rain_days_30d"] + 1)
    out["dry_days_30d"] = 30 - out["rain_days_30d"]
    out["rain_ratio_short_long"] = out["rain_sum_7d"] / (out["rain_sum_30d"] + EPS)
    out["rain_trend_90d"] = out["rain_sum_30d"] / (out["rain_sum_90d"] / 3 + EPS)

    # --- Vegetation dynamics ------------------------------------------------------
    out["ndvi_change"] = out["ndvi_30d"] - out["ndvi_90d"]

    # --- Demographic x climate interaction ----------------------------------------
    out["age_group"] = out["age"].apply(_age_group).astype("category")
    out["age_heat_interaction"] = out["age"] * out["heat_surge_30d"]
    out["age_hot_days_interaction"] = out["age"] * out["hot_days_30d"]

    # --- Geographic / topography ---------------------------------------------------
    out["district"] = out["location"].apply(_extract_district).astype("category")
    out["zone"] = out["zone"].astype("category")
    out["gender"] = out["gender"].astype("category")

    return out


def get_feature_columns(df: pd.DataFrame):
    """Return (feature_columns, categorical_columns) to feed into LightGBM."""
    drop_cols = {
        config.ID_COL,
        config.DATE_COL,
        config.TARGET,
        "location",  # free text, near-zero ID overlap between train/test
        "month",  # superseded by month_sin/month_cos
        "year",  # superseded by year_trend
    }
    categorical_columns = [
        c for c in ["zone", "gender", "age_group", "district"] if c in df.columns
    ]
    feature_columns = [c for c in df.columns if c not in drop_cols]
    return feature_columns, categorical_columns
