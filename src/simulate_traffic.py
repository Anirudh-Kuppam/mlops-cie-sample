import requests
import pandas as pd
import time
import random

API_URL = "http://127.0.0.1:8500/estimate"

# Load datasets
train_df = pd.read_csv("data/training_data.csv")
new_df = pd.read_csv("data/new_data.csv")

# Remove target column
train_df = train_df.drop("job_completion_min", axis=1)
new_df = new_df.drop("job_completion_min", axis=1)

def send_request(row):
    payload = {
        "gpu_memory_gb": int(row["gpu_memory_gb"]),
        "batch_size": int(row["batch_size"]),
        "model_params_millions": int(row["model_params_millions"]),
        "queue_depth": int(row["queue_depth"])
    }

    try:
        res = requests.post(API_URL, json=payload)
        print(res.json())
    except Exception as e:
        print("Error:", e)

# 🔵 40 NORMAL REQUESTS
print("Sending normal traffic...")
for _ in range(40):
    row = train_df.sample(1).iloc[0]
    send_request(row)
    time.sleep(0.2)  # small delay

# 🔴 10 DRIFTED REQUESTS
print("Sending drifted traffic...")
for _ in range(10):
    row = new_df.sample(1).iloc[0]
    send_request(row)
    time.sleep(0.2)

print("Done sending 50 requests!")