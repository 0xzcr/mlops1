"""
Serve the trained model.

    uvicorn serve:app --port 8000
    curl -s localhost:8000/predict -H 'content-type: application/json' \
         -d '{"features": {"Gr Liv Area": 1800, "Overall Qual": 7, "Year Built": 2005}}'

Any feature left out is filled with the training data's typical value, so partial input works.
"""

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from run_pipeline import DATA_PATH, MODEL_PATH
from src.feature_engineering import split_features_and_target
from src.handle_missing_values import handle_missing_values
from src.ingest_data import ingest

app = FastAPI(title="house-price-predictor")
model = joblib.load(MODEL_PATH)

# a typical house (median number, most common category), used for features the caller omits
training_features, _ = split_features_and_target(handle_missing_values(ingest(DATA_PATH)))
numeric = training_features.select_dtypes("number")
text = training_features.drop(columns=numeric.columns)
TYPICAL_HOUSE = {**numeric.median().to_dict(), **text.mode().iloc[0].to_dict()}


class PredictRequest(BaseModel):
    features: dict[str, float | int | str]


@app.post("/predict")
def predict(request: PredictRequest) -> dict:
    unknown = set(request.features) - set(TYPICAL_HOUSE)
    if unknown:
        raise HTTPException(status_code=422, detail=f"unknown features: {sorted(unknown)}")
    row = pd.DataFrame([{**TYPICAL_HOUSE, **request.features}])[training_features.columns]
    return {"predicted_price_usd": round(float(np.expm1(model.predict(row)[0])), 2)}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
