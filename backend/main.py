# backend/main.py
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, Optional
import pandas as pd
import numpy as np
import io

app = FastAPI()

# Enable CORS for frontend running on localhost:3000
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For dev only; restrict in production
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

# Simple in-memory cache for uploaded datasets and state per session (using 'default' key)
DATA_CACHE = {}

# Data preprocessing function
def preprocess_df(df: pd.DataFrame):
    # Fill missing values with column means
    df = df.fillna(df.mean())
    # Remove outliers using z-score threshold
    z_scores = (df - df.mean()) / df.std()
    df = df[(np.abs(z_scores) < 3).all(axis=1)]
    # Normalize using min-max scaling
    df_norm = (df - df.min()) / (df.max() - df.min())
    return df_norm

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        if file.filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(contents))
        elif file.filename.endswith(".parquet"):
            df = pd.read_parquet(io.BytesIO(contents))
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format")
        preview = df.head(10).to_dict(orient="records")
        columns = list(df.columns)
        DATA_CACHE['default'] = {'raw': df, 'processed': None, 'mapping': None}
        return {"success": True, "preview": preview, "columns": columns}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/upload_mapped")
async def upload_mapped(file: UploadFile = File(...), mapping: Optional[Dict[str, str]] = Form(...)):
    contents = await file.read()
    if not mapping:
        raise HTTPException(status_code=400, detail="Missing column mapping")
    try:
        if file.filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(contents))
        elif file.filename.endswith(".parquet"):
            df = pd.read_parquet(io.BytesIO(contents))
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format")
        # Mapping keys = expected columns (temperature, pressure, gas_flow, label)
        # Values = original dataset column names
        # Rename dataset columns to expected names
        rename_map = {original: expected for expected, original in mapping.items()}
        df = df.rename(columns=rename_map)
        required = {"temperature", "pressure", "gas_flow"}
        if not required.issubset(set(mapping.keys())):
            missing = required - set(mapping.keys())
            raise HTTPException(status_code=400, detail=f"Missing required columns in mapping: {missing}")

        select_cols = list(required)
        if "label" in mapping:
            select_cols.append("label")
        if not set(select_cols).issubset(set(df.columns)):
            missing = set(select_cols) - set(df.columns)
            raise HTTPException(status_code=400, detail=f"Missing columns in data after renaming: {missing}")

        df = df[select_cols]
        sensors_df = df[list(required)]
        processed_df = preprocess_df(sensors_df)
        if "label" in df.columns:
            processed_df["label"] = df["label"]
        DATA_CACHE["default"] = {
            "raw": df,
            "processed": processed_df,
            "mapping": mapping,
        }
        preview = processed_df.head(10).to_dict(orient="records")
        return {"success": True, "processed_data": preview}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/train")
async def train_model(request: Dict):
    # Simulated training (add real ML logic here)
    import time
    time.sleep(2)  # simulate delay
    loss_history = [0.4, 0.3, 0.25, 0.22, 0.2]
    accuracy_history = [0.7, 0.82, 0.9, 0.92, 0.925]
    accuracy = accuracy_history[-1]
    return {"success": True, "accuracy": accuracy, "loss_history": loss_history, "accuracy_history": accuracy_history}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        if file.filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(contents))
        elif file.filename.endswith(".parquet"):
            df = pd.read_parquet(io.BytesIO(contents))
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format")
        # Simulate prediction results
        prediction = "Good"
        confidence = 0.85
        sensor_deviations = {col: float(np.random.rand() * 0.05) for col in df.columns}
        return {
            "success": True,
            "prediction": prediction,
            "confidence": confidence,
            "sensor_deviations": sensor_deviations,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/explain")
async def explain():
    # Dummy SHAP and correlation data
    shap_summary = {"temperature": 0.5, "pressure": 0.3, "gas_flow": 0.2}
    correlation_matrix = [
        [1, 0.3, 0.2],
        [0.3, 1, 0.4],
        [0.2, 0.4, 1],
    ]
    return {"shap_summary": shap_summary, "correlation_matrix": correlation_matrix, "success": True}

# Run backend with:
# uvicorn main:app --reload
