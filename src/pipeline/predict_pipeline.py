"""Predict one student's reading score with the saved model."""
import json
import math
from pathlib import Path

import joblib
import pandas as pd

from src.exception import InvalidStudentError, ModelNotTrainedError
from src.schema import CATEGORICAL_FEATURES, FEATURES, MAX_SCORE, MIN_SCORE, NUMERIC_FEATURES
from src.utils import ARTIFACTS_DIR, METRICS_FILE, MODEL_FILE


def validate_student(student: dict) -> dict:
    """Return the student's features, cleaned, or raise InvalidStudentError."""
    if not isinstance(student, dict):
        raise InvalidStudentError("Expected an object with the student's details")

    clean = {}
    for name, allowed in CATEGORICAL_FEATURES.items():
        value = student.get(name)
        if value not in allowed:
            raise InvalidStudentError(f"{name} must be one of: {', '.join(allowed)}")
        clean[name] = value
    for name in NUMERIC_FEATURES:
        try:
            value = float(student.get(name))
        except (TypeError, ValueError):
            value = math.nan
        if not MIN_SCORE <= value <= MAX_SCORE:  # also false for NaN
            raise InvalidStudentError(f"{name} must be a number from {MIN_SCORE} to {MAX_SCORE}")
        clean[name] = value
    return clean


class Predictor:
    def __init__(self, directory: Path = ARTIFACTS_DIR):
        try:
            self.model = joblib.load(directory / MODEL_FILE)
            self.metrics = json.loads((directory / METRICS_FILE).read_text())
        except FileNotFoundError as error:
            raise ModelNotTrainedError(
                "No trained model found. Run: python -m src.pipeline.train_pipeline"
            ) from error

    def predict(self, student: dict) -> float:
        row = pd.DataFrame([validate_student(student)], columns=FEATURES)
        return min(max(float(self.model.predict(row)[0]), MIN_SCORE), MAX_SCORE)
