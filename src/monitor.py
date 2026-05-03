import pandas as pd
import json

train = pd.read_csv("data/training_data.csv")

train_mean_params = train["model_params_millions"].mean()
train_mean_queue = train["queue_depth"].mean()

# Load logs
logs = []
with open("logs/predictions.jsonl") as f:
    for line in f:
        logs.append(json.loads(line))

live_df = pd.DataFrame([l["input"] for l in logs])

live_mean_params = live_df["model_params_millions"].mean()
live_mean_queue = live_df["queue_depth"].mean()

alerts = []

def check(feature, train_mean, live_mean, threshold):
    shift = abs(train_mean - live_mean)
    status = "ALERT" if shift > threshold else "OK"
    return {
        "feature": feature,
        "train_mean": train_mean,
        "live_mean": live_mean,
        "shift": shift,
        "threshold": threshold,
        "status": status
    }

alerts.append(check("model_params_millions", train_mean_params, live_mean_params, 500))
alerts.append(check("queue_depth", train_mean_queue, live_mean_queue, 5))

drift = any(a["status"] == "ALERT" for a in alerts)

# Save JSON
with open("results/step3_monitoring.json", "w") as f:
    json.dump({
        "total_predictions": len(logs),
        "mean_prediction": sum(l["prediction"] for l in logs) / len(logs),
        "drift_detected": drift,
        "alerts": alerts
    }, f, indent=2)