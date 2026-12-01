"""Run: .venv/bin/python -m pytest -q"""

import numpy as np
import pandas as pd

from src.handle_missing_values import DropMostlyEmptyColumns, FillMissingValues
from src.outlier_detection import remove_documented_outliers


def test_mostly_empty_columns_are_dropped():
    df = pd.DataFrame({"kept": [1, 2, None, 4], "dropped": [None, None, None, 1]})
    assert list(DropMostlyEmptyColumns().handle(df).columns) == ["kept"]


def test_fill_uses_median_and_mode():
    df = pd.DataFrame({"area": [1.0, 3.0, None], "zone": ["RL", "RL", None]})
    filled = FillMissingValues().handle(df)
    assert filled["area"].tolist() == [1.0, 3.0, 2.0]
    assert filled["zone"].tolist() == ["RL", "RL", "RL"]


def test_only_houses_over_4000_sqft_are_dropped():
    df = pd.DataFrame({"Gr Liv Area": [900, 2500, 4000, 5600]})
    assert remove_documented_outliers(df)["Gr Liv Area"].tolist() == [900, 2500, 4000]


def test_pipeline_end_to_end(tmp_path):
    from run_pipeline import run

    metrics = run(tracking_uri=f"sqlite:///{tmp_path}/mlflow.db")
    assert metrics["r2_log"] > 0.85          # Ames is a well-behaved dataset; a broken pipeline lands far below
    assert metrics["rmse_usd"] < 40_000
    assert np.isfinite(metrics["mae_usd"])
