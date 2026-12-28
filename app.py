
import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "best_model.joblib"
META_PATH = ARTIFACTS / "model_metadata.json"

if not MODEL_PATH.exists() or not META_PATH.exists():
    raise RuntimeError(
        "Trained model artifacts are missing. Run train_and_select.py before starting the API."
    )

model = joblib.load(MODEL_PATH)
metadata = json.loads(META_PATH.read_text())
FEATURES = metadata["feature_names"]

app = FastAPI(
    title="House Price Prediction API",
    description="Predicts house price per unit area using the selected UCI model.",
    version="1.0.0"
)

class HouseFeatures(BaseModel):
    X1_transaction_date: float = Field(..., examples=[2013.5])
    X2_house_age: float = Field(..., examples=[15.0])
    X3_distance_to_the_nearest_MRT_station: float = Field(..., examples=[800.0])
    X4_number_of_convenience_stores: float = Field(..., examples=[5.0])
    X5_latitude: float = Field(..., examples=[24.98])
    X6_longitude: float = Field(..., examples=[121.54])

API_TO_UCI = {
    "X1_transaction_date": "X1 transaction date",
    "X2_house_age": "X2 house age",
    "X3_distance_to_the_nearest_MRT_station": "X3 distance to the nearest MRT station",
    "X4_number_of_convenience_stores": "X4 number of convenience stores",
    "X5_latitude": "X5 latitude",
    "X6_longitude": "X6 longitude",
}

@app.get("/")
def home():
    return {
        "message": "House Price Prediction API is running",
        "documentation": "/docs",
        "prediction_endpoint": "POST /predict"
    }

@app.get("/model-info")
def model_info():
    return metadata

@app.post("/predict")
def predict(payload: HouseFeatures):
    try:
        values = payload.model_dump()
        uci_values = {API_TO_UCI[key]: value for key, value in values.items()}
        row = pd.DataFrame([[uci_values[name] for name in FEATURES]], columns=FEATURES)
        prediction = float(model.predict(row)[0])
        return {
            "predicted_house_price_per_unit_area": prediction,
            "unit": "10000 New Taiwan Dollar per Ping (UCI dataset target)",
            "selected_mlflow_run_id": metadata["best_run_id"],
            "model": metadata["best_run_name"]
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
