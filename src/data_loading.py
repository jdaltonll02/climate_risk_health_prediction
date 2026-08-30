"""Load the competition CSVs and merge in the downloaded climate features."""

import pandas as pd

from src import config


def load_raw_data():
    """Return (train, test) with the downloaded climate/environmental features merged on ID."""
    train = pd.read_csv(config.TRAIN_PATH)
    test = pd.read_csv(config.TEST_PATH)
    climate = pd.read_csv(config.CLIMATE_FEATURES_PATH).drop(columns=[config.DATE_COL])

    train = train.merge(climate, on=config.ID_COL, how="left")
    test = test.merge(climate, on=config.ID_COL, how="left")

    return train, test
