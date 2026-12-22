"""Paths, saving and scoring shared by the components."""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "stud.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_FILE = "model.joblib"
METRICS_FILE = "metrics.json"


def save_artifacts(model, metrics: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / MODEL_FILE)
    (directory / METRICS_FILE).write_text(json.dumps(metrics, indent=2) + "\n")


def score(actual, predicted) -> dict:
    """The notebook's three measures, plus the error that 80% of students fall within."""
    errors = np.abs(np.asarray(actual) - np.asarray(predicted))
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(root_mean_squared_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
        "error_80": float(np.quantile(errors, 0.8)),
    }
