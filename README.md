# House Price MLOps Pipeline — Assignment 2

Dataset: UCI Real Estate Valuation (ID 477).

## Components
- Apache Airflow DAG: `dags/house_price_dag.py`
- Training, MLflow tracking, best-model selection: `train_and_select.py`
- FastAPI prediction service: `app.py`
- Model outputs: `artifacts/`
- MLflow local tracking store: `mlruns/`

## Run locally
Install dependencies using a Python version supported by the pinned Airflow release and its official constraints.
Run training:
`python train_and_select.py`

Start API:
`uvicorn app:app --host 127.0.0.1 --port 8000`
Swagger:
`http://127.0.0.1:8000/docs`

MLflow:
`mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000`

Prediction endpoint:
`POST http://127.0.0.1:8000/predict`

Example JSON:
```json
{
  "X1_transaction_date": 2013.5,
  "X2_house_age": 15.0,
  "X3_distance_to_the_nearest_MRT_station": 800.0,
  "X4_number_of_convenience_stores": 5,
  "X5_latitude": 24.98,
  "X6_longitude": 121.54
}
```

The sample request is a manually constructed datapoint and is not selected from the training/test rows.
