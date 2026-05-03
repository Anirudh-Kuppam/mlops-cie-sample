import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
import json

# Load data
train = pd.read_csv("data/training_data.csv")
new = pd.read_csv("data/new_data.csv")

combined = pd.concat([train, new])

X = train.drop("job_completion_min", axis=1)
y = train["job_completion_min"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Champion model
champion = GradientBoostingRegressor()
champion.fit(X_train, y_train)
champion_preds = champion.predict(X_test)
champion_rmse = np.sqrt(mean_squared_error(y_test, champion_preds))

# Retrained model
X_comb = combined.drop("job_completion_min", axis=1)
y_comb = combined["job_completion_min"]

new_model = GradientBoostingRegressor()
new_model.fit(X_comb, y_comb)
new_preds = new_model.predict(X_test)
new_rmse = np.sqrt(mean_squared_error(y_test, new_preds))

improvement = champion_rmse - new_rmse

action = "promoted" if improvement >= 0.5 else "kept_champion"

with open("results/step4_retraining.json", "w") as f:
    json.dump({
        "original_data_rows": len(train),
        "new_data_rows": len(new),
        "combined_data_rows": len(combined),
        "champion_rmse": champion_rmse,
        "retrained_rmse": new_rmse,
        "improvement": improvement,
        "min_improvement_threshold": 0.5,
        "action": action,
        "comparison_metric": "rmse"
    }, f, indent=2)