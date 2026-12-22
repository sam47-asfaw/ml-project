"""Train and save the model: python -m src.pipeline.train_pipeline"""
from pathlib import Path

from src.components.data_ingestion import load_data, split_data
from src.components.model_trainer import train_best_model
from src.logger import setup_logging
from src.utils import ARTIFACTS_DIR, DATA_PATH, save_artifacts


def run(data_path: Path = DATA_PATH, output: Path = ARTIFACTS_DIR, models: dict | None = None) -> dict:
    train, test = split_data(load_data(data_path))
    model, metrics = train_best_model(train, test, models)
    save_artifacts(model, metrics, output)
    return metrics


if __name__ == "__main__":
    setup_logging()
    metrics = run()
    print(f"\n{'Model':<20}Cross-validated RMSE")
    for name, rmse in metrics["cross_validated_rmse"].items():
        print(f"{name:<20}{rmse:.3f}")
    test = metrics["test"]
    print(f"\nSaved {metrics['model']}: test R2 {test['r2']:.3f}, RMSE {test['rmse']:.2f}, MAE {test['mae']:.2f}")
