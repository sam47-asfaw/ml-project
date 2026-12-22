"""Turn a student's details into the numbers a model works on."""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """One-hot encode the categories and scale the scores.

    It is fitted inside each model's pipeline, so it never sees the test set.
    """
    return ColumnTransformer(
        [
            (
                "categories",
                OneHotEncoder(categories=list(CATEGORICAL_FEATURES.values())),
                list(CATEGORICAL_FEATURES),
            ),
            ("scores", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
