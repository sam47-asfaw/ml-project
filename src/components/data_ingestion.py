"""Read the dataset, check it and split it into training and test sets."""
import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.exception import ScorePredictorError
from src.schema import CATEGORICAL_FEATURES, FEATURES, MAX_SCORE, MIN_SCORE, NUMERIC_FEATURES, TARGET
from src.utils import DATA_PATH

logger = logging.getLogger(__name__)

TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)

    missing = set([*FEATURES, TARGET]) - set(df.columns)
    if missing:
        raise ScorePredictorError(f"{path} has no column(s): {', '.join(sorted(missing))}")

    df = df[[*FEATURES, TARGET]]
    if df.isna().any(axis=None):
        raise ScorePredictorError(f"{path} has empty cells")
    for column, allowed in CATEGORICAL_FEATURES.items():
        unknown = set(df[column]) - set(allowed)
        if unknown:
            raise ScorePredictorError(f"{path} has unknown values in {column}: {sorted(unknown)}")
    for column in [*NUMERIC_FEATURES, TARGET]:
        if not df[column].between(MIN_SCORE, MAX_SCORE).all():
            raise ScorePredictorError(f"{path} has a {column} outside {MIN_SCORE}-{MAX_SCORE}")

    logger.info("Read %d students from %s", len(df), path)
    return df


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep 80% for training and hold back 20% for the final test."""
    return train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
