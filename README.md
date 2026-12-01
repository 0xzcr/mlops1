# mlops1

An end-to-end MLOps practice project: predict house sale prices for the Ames, Iowa dataset (2,930 sales, 80 features), from a zipped raw file to a tracked, versioned model behind an HTTP API.

```
data/archive.zip
  -> ingest           src/ingest_data.py          factory: .zip or .csv -> DataFrame
  -> missing values   src/handle_missing_values   drop mostly-empty columns, fill the rest (median / mode)
  -> features         src/feature_engineering     log1p(SalePrice) target, one-hot categoricals
  -> outliers         src/outlier_detection       the dataset author's rule: drop > 4,000 sq ft partial sales
  -> train            src/model_building          one sklearn Pipeline (preprocessing + gradient boosting)
  -> evaluate         src/model_evaluator         RMSE / MAE in dollars, R^2 on the log scale
  -> track            MLflow (SQLite)             params, metrics and the model per run
  -> serve            serve.py                    FastAPI /predict
```

## Results (held-out 20%, 586 houses)

| Metric | Value |
|---|---|
| RMSE | $26,440 |
| MAE | $13,545 |
| R² (log price) | 0.938 |

Outlier handling was chosen by measurement. Trimming by price (IQR on SalePrice) removed every legitimately expensive house and pushed the top-decile RMSE to $70k. The documented living-area rule keeps it at $46k with the same overall error.

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python run_pipeline.py                      # trains, logs to MLflow, writes models/model.joblib
.venv/bin/python -m pytest -q                         # step tests + an end-to-end run
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
.venv/bin/uvicorn serve:app --port 8000
curl -s localhost:8000/predict -H 'content-type: application/json' \
     -d '{"features": {"Gr Liv Area": 1800, "Overall Qual": 7, "Year Built": 2005}}'
# {"predicted_price_usd": ...}
```

`/predict` accepts any subset of the original columns and fills the rest with a typical house. It rejects unknown column names with a 422.

ZenML (in the original requirements) is not used: version 0.64 doesn't support current Python, and a plain runner plus MLflow covers the same steps.
