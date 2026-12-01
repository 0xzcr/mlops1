import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline

from src.feature_engineering import make_preprocessor

MODEL_PARAMS = {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8, "random_state": 42}


def build_model(features: pd.DataFrame) -> Pipeline:
    """Preprocessing and the regressor in one object, so serving can't drift from training."""
    return Pipeline([
        ("preprocess", make_preprocessor(features)),
        ("regressor", GradientBoostingRegressor(**MODEL_PARAMS)),
    ])
