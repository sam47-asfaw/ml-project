"""Fill in the web page, for the Flask app or as a standalone demo."""
import json

from sklearn.pipeline import Pipeline

from src.exception import ScorePredictorError
from src.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.utils import ROOT

TEMPLATE = ROOT / "web" / "index.html"
PLACEHOLDER = "__PAGE_DATA__"


def export_linear_model(model: Pipeline) -> dict:
    """Reduce a linear pipeline to one intercept and one weight per input.

    The scaling is folded into the weights, so a prediction is a plain sum.
    """
    preprocessor, regressor = model[0], model[-1]
    if not hasattr(regressor, "coef_"):
        raise ScorePredictorError(
            f"The standalone demo needs a linear model, not {type(regressor).__name__}"
        )
    weights = iter(regressor.coef_.tolist())
    categories = {
        name: {value: next(weights) for value in values}
        for name, values in CATEGORICAL_FEATURES.items()
    }
    scaler = preprocessor.named_transformers_["scores"]
    scores = {}
    intercept = float(regressor.intercept_)
    for name, mean, scale in zip(NUMERIC_FEATURES, scaler.mean_.tolist(), scaler.scale_.tolist()):
        weight = next(weights) / scale
        scores[name] = weight
        intercept -= weight * mean
    return {"intercept": intercept, "categories": categories, "scores": scores}


def render_page(metrics: dict, linear_model: dict | None = None) -> str:
    """With linear_model the page predicts by itself; without it, it calls the API."""
    data = {
        "categories": CATEGORICAL_FEATURES,
        "metrics": metrics,
        "linearModel": linear_model,
    }
    return TEMPLATE.read_text(encoding="utf-8").replace(
        PLACEHOLDER, json.dumps(data).replace("<", "\\u003c")
    )
