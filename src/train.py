import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Load data
df = pd.read_csv("data/training_data.csv")

X = df.drop("job_completion_min", axis=1)
y = df["job_completion_min"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Metrics function
def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return mae, rmse, r2, mape

mlflow.set_experiment("gpuforge-job-completion")

results = []

models = {
    "Ridge": Ridge(),
    "GradientBoosting": GradientBoostingRegressor()
}

for name, model in models.items():
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mae, rmse, r2, mape = evaluate(y_test, preds)

        # Log
        mlflow.log_params(model.get_params())
        mlflow.log_metrics({
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "mape": mape
        })
        mlflow.set_tag("experiment_type", "baseline_comparison")

        mlflow.sklearn.log_model(model, name)

        results.append({
            "name": name,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "mape": mape
        })

# Select best
best = min(results, key=lambda x: x["rmse"])


import joblib

# Save BEST model only
best_model_name = best["name"]

if best_model_name == "Ridge":
    final_model = Ridge()
elif best_model_name == "GradientBoosting":
    final_model = GradientBoostingRegressor()

# Train again on full training data
final_model.fit(X_train, y_train)

# Save model
joblib.dump(final_model, "models/best_model.pkl")

# Save JSON
import json
with open("results/step1_tracking.json", "w") as f:
    json.dump({
        "experiment_name": "gpuforge-job-completion",
        "models": results,
        "best_model": best["name"],
        "best_metric_name": "rmse",
        "best_metric_value": best["rmse"]
    }, f, indent=2)