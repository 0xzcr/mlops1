import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline


def evaluate(model: Pipeline, features: pd.DataFrame, log_target: pd.Series) -> dict:
    """Errors in dollars (undoing the log), and R^2 on the log scale the model was fit on."""
    predicted_log = model.predict(features)
    actual = np.expm1(log_target)
    predicted = np.expm1(predicted_log)
    return {
        "rmse_usd": float(root_mean_squared_error(actual, predicted)),
        "mae_usd": float(mean_absolute_error(actual, predicted)),
        "r2_log": float(r2_score(log_target, predicted_log)),
    }
