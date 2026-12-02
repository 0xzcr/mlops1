import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

TARGET = "SalePrice"
ID_COLUMNS = ["Order", "PID"]  # row identifiers, not features


def split_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Features, and the target on a log scale: prices are right-skewed and errors are relative."""
    features = df.drop(columns=[TARGET, *ID_COLUMNS], errors="ignore")
    return features, np.log1p(df[TARGET])


def make_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Numbers pass through (trees don't need scaling); text columns are one-hot encoded."""
    numeric = features.select_dtypes("number").columns.tolist()
    text = features.columns.difference(numeric).tolist()
    return ColumnTransformer([
        ("numeric", "passthrough", numeric),
        ("text", OneHotEncoder(handle_unknown="ignore"), text),
    ])
