"""
End-to-end training pipeline, tracked with MLflow.

    python run_pipeline.py                 # ingest -> clean -> train -> evaluate -> log -> save
    mlflow ui --backend-store-uri sqlite:///mlflow.db   # compare runs

Writes models/model.joblib, which serve.py loads.
"""

from pathlib import Path

import joblib
import mlflow
from sklearn.model_selection import train_test_split

from src.feature_engineering import TARGET, split_features_and_target
from src.handle_missing_values import handle_missing_values
from src.ingest_data import ingest
from src.model_building import MODEL_PARAMS, build_model
from src.model_evaluator import evaluate
from src.outlier_detection import remove_documented_outliers

DATA_PATH = "data/archive.zip"
MODEL_PATH = Path("models/model.joblib")


def run(data_path: str = DATA_PATH, tracking_uri: str = "sqlite:///mlflow.db") -> dict:
    df = ingest(data_path)
    df = handle_missing_values(df)
    features, log_target = split_features_and_target(df)
    train_x, test_x, train_y, test_y = train_test_split(features, log_target, test_size=0.2, random_state=42)

    # outliers are removed from training rows only; the test set stays as the world gives it
    train = remove_documented_outliers(train_x.assign(**{TARGET: train_y}))
    train_x, train_y = train.drop(columns=[TARGET]), train[TARGET]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("house-prices")
    with mlflow.start_run():
        model = build_model(train_x).fit(train_x, train_y)
        metrics = evaluate(model, test_x, test_y)
        mlflow.log_params({**MODEL_PARAMS, "train_rows": len(train_x), "test_rows": len(test_x)})
        mlflow.log_metrics(metrics)
        # skops asks which non-default types to trust; the tree nodes come from the model we just trained
        mlflow.sklearn.log_model(model, name="model", skops_trusted_types=["sklearn.tree._tree.Tree"])

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return metrics


if __name__ == "__main__":
    for name, value in run().items():
        print(f"{name:>9}: {value:,.3f}")
