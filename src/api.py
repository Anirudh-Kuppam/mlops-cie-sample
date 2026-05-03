from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import numpy as np

# 👉 ADD THESE IMPORTS
import json
from datetime import datetime

app = FastAPI()

model = joblib.load("models/best_model.pkl")

class InputData(BaseModel):
    gpu_memory_gb: int = Field(..., ge=8, le=80)
    batch_size: int = Field(..., ge=8, le=256)
    model_params_millions: int = Field(..., ge=10, le=7000)
    queue_depth: int = Field(..., ge=1, le=20)

@app.get("/status")
def status():
    return {"status": "running", "model": "best_model", "version": "1.0"}

@app.post("/estimate")
def estimate(data: InputData):

    # Step 1: Prepare input
    features = np.array([[ 
        data.gpu_memory_gb,
        data.batch_size,
        data.model_params_millions,
        data.queue_depth
    ]])

    # Step 2: Prediction
    prediction = model.predict(features)[0]

    # 🔥 Step 3: ADD LOGGING HERE (IMPORTANT)
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "input": data.dict(),
        "prediction": float(prediction),
        "endpoint": "/estimate"
    }

    with open("logs/predictions.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    # Step 4: Return response
    return {"prediction": float(prediction)}