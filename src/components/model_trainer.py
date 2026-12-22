"""Compare the notebook's nine models and keep the best one."""
import logging

import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.components.data_ingestion import RANDOM_STATE
from src.components.data_transformation import build_preprocessor
from src.schema import FEATURES, TARGET
from src.utils import score

logger = logging.getLogger(__name__)

FOLDS = 5


def candidate_models() -> dict:
    return {
        "Linear Regression": LinearRegression(),
        "Lasso": Lasso(),
        "Ridge": Ridge(),
        "K-Neighbors": KNeighborsRegressor(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(random_state=RANDOM_STATE),
        "XGBoost": XGBRegressor(random_state=RANDOM_STATE),
        "CatBoost": CatBoostRegressor(
            verbose=False, allow_writing_files=False, random_state=RANDOM_STATE
        ),
        "AdaBoost": AdaBoostRegressor(random_state=RANDOM_STATE),
    }


def compare_models(train: pd.DataFrame, models: dict) -> dict[str, float]:
    """Mean cross-validated RMSE of each model on the training set, best first."""
    folds = KFold(FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    for name, model in models.items():
        rmse = -cross_val_score(
            make_pipeline(build_preprocessor(), model),
            train[FEATURES],
            train[TARGET],
            cv=folds,
            scoring="neg_root_mean_squared_error",
        ).mean()
        logger.info("%-18s cross-validated RMSE %.3f", name, rmse)
        results[name] = float(rmse)
    return dict(sorted(results.items(), key=lambda item: item[1]))


def train_best_model(
    train: pd.DataFrame, test: pd.DataFrame, models: dict | None = None
) -> tuple[Pipeline, dict]:
    """Pick a model by cross-validation, then score it once on the test set."""
    models = models or candidate_models()
    comparison = compare_models(train, models)
    best = next(iter(comparison))

    pipeline = make_pipeline(build_preprocessor(), models[best])
    pipeline.fit(train[FEATURES], train[TARGET])
    test_scores = score(test[TARGET], pipeline.predict(test[FEATURES]))
    logger.info("Best model: %s, test R2 %.3f, RMSE %.2f", best, test_scores["r2"], test_scores["rmse"])

    return pipeline, {
        "model": best,
        "test": test_scores,
        "cross_validated_rmse": comparison,
        "average_score": float(train[TARGET].mean()),
        "students": {"train": len(train), "test": len(test)},
    }
