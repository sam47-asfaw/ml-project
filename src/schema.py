"""The columns of the dataset: the one place that names them."""

TARGET = "reading_score"

NUMERIC_FEATURES = ["math_score", "writing_score"]

CATEGORICAL_FEATURES = {
    "gender": ["female", "male"],
    "race_ethnicity": ["group A", "group B", "group C", "group D", "group E"],
    "parental_level_of_education": [
        "some high school",
        "high school",
        "some college",
        "associate's degree",
        "bachelor's degree",
        "master's degree",
    ],
    "lunch": ["free/reduced", "standard"],
    "test_preparation_course": ["none", "completed"],
}

FEATURES = [*CATEGORICAL_FEATURES, *NUMERIC_FEATURES]

MIN_SCORE, MAX_SCORE = 0, 100
