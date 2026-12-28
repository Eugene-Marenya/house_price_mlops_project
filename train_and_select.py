
import os, json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(os.environ.get("PROJECT_ROOT", "/content/house_price_mlops")).resolve()
ARTIFACTS = ROOT / "artifacts"
MLRUNS = ROOT / "mlruns"
ARTIFACTS.mkdir(parents=True, exist_ok=True)
MLRUNS.mkdir(parents=True, exist_ok=True)

# Use a local file-backed MLflow store that persists within this Colab runtime.
mlflow.set_tracking_uri(MLRUNS.as_uri())
mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:////content/house_price_mlops/mlflow.db"))
# FORCE SQLITE TRACKING BACKEND
mlflow.set_tracking_uri(
    "sqlite:////content/house_price_mlops/mlflow.db"
)
mlflow.set_registry_uri(
    "sqlite:////content/house_price_mlops/mlflow.db"
)

mlflow.set_experiment("UCI_Real_Estate_House_Price")

# Fetch the assignment dataset from the UCI Machine Learning Repository.
dataset = fetch_ucirepo(id=477)
X = dataset.data.features.copy()
y_raw = dataset.data.targets

if isinstance(y_raw, pd.DataFrame):
    y = y_raw.iloc[:, 0].copy()
else:
    y = pd.Series(y_raw).copy()

# Make all predictors numeric and remove rows with missing targets.
X = X.apply(pd.to_numeric, errors="coerce")
y = pd.to_numeric(y, errors="coerce")
valid = y.notna()
X, y = X.loc[valid].copy(), y.loc[valid].copy()

# Fill any missing numeric predictors using training-data medians.
# This dataset normally has complete values; this also makes the script robust.
X = X.fillna(X.median(numeric_only=True))
if X.isna().any().any():
    raise ValueError("Some feature columns contain only missing values.")

feature_names = list(X.columns)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

configs = [
    {"n_estimators": 100, "max_depth": 5, "min_samples_split": 2},
    {"n_estimators": 200, "max_depth": 10, "min_samples_split": 2},
    {"n_estimators": 300, "max_depth": None, "min_samples_split": 4},
]

# Avoid nested MLflow runs when the script is re-executed by Airflow or Colab.
if mlflow.active_run() is not None:
    mlflow.end_run()

results = []
fitted_models = []

for run_number, params in enumerate(configs, start=1):
    model = RandomForestRegressor(
        **params, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    mae = float(mean_absolute_error(y_test, predictions))
    r2 = float(r2_score(y_test, predictions))

    with mlflow.start_run(run_name=f"RandomForest_{run_number}") as run:
        mlflow.log_params(params)
        mlflow.log_param("dataset", "UCI Real Estate Valuation (ID 477)")
        mlflow.log_param("validation_split", "test_size=0.20, random_state=42")
        mlflow.log_metrics({"rmse": rmse, "mae": mae, "r2": r2})

        # Force pickle serialization to avoid skops untrusted types audit exceptions
        mlflow.sklearn.log_model(model, artifact_path="model", serialization_format="pickle")

        results.append({
            "run_id": run.info.run_id,
            "run_name": run.info.run_name,
            "n_estimators": params["n_estimators"],
            "max_depth": params["max_depth"],
            "min_samples_split": params["min_samples_split"],
            "rmse": rmse,
            "mae": mae,
            "r2": r2
        })

    fitted_models.append(model)
    print(f"Completed run {run_number}: RMSE={rmse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")

# Lower RMSE is the primary selection metric for this regression task.
results_df = pd.DataFrame(results).sort_values("rmse").reset_index(drop=True)
best_row = results_df.iloc[0]
best_index = results.index(results_df.iloc[0].to_dict()) if False else int(
    np.argmin([row["rmse"] for row in results])
)
best_model = fitted_models[best_index]

model_path = ARTIFACTS / "best_model.joblib"
joblib.dump(best_model, model_path)

metadata = {
    "best_run_id": str(best_row["run_id"]),
    "best_run_name": str(best_row["run_name"]),
    "selection_metric": "rmse",
    "best_metrics": {
        "rmse": float(best_row["rmse"]),
        "mae": float(best_row["mae"]),
        "r2": float(best_row["r2"])
    },
    "best_params": {
        "n_estimators": int(best_row["n_estimators"]),
        "max_depth": None if pd.isna(best_row["max_depth"]) else int(best_row["max_depth"]),
        "min_samples_split": int(best_row["min_samples_split"])
    },
    "feature_names": feature_names,
    "dataset": "UCI Real Estate Valuation (ID 477)",
    "target": "Y house price of unit area",
    "training_rows": int(len(X_train)),
    "test_rows": int(len(X_test))
}

(ARTIFACTS / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
results_df.to_csv(ARTIFACTS / "experiment_results.csv", index=False)

# Verify all expected outputs before the script exits successfully.
required = [
    ARTIFACTS / "best_model.joblib",
    ARTIFACTS / "model_metadata.json",
    ARTIFACTS / "experiment_results.csv"
]
missing = [str(p) for p in required if not p.exists() or p.stat().st_size == 0]
if missing:
    raise RuntimeError(f"Training did not create required artifacts: {missing}")

print("\nMODEL EXPERIMENT RESULTS (sorted by RMSE)")
print(results_df.to_string(index=False))
print("\nSELECTED MODEL")
print(json.dumps(metadata, indent=2))
print("\nARTIFACTS CREATED:")
for path in required:
    print(path, path.stat().st_size, "bytes")
