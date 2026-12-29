"""
FastAPI prediction service for Human Stress Detection Based on Sleeping Habits.

POST /predict  with raw nightly sleep data -> {"stress_level": ..., "confidence": ..., "recommendation": ...}
GET  /health   -> service + model status
GET  /model-info -> best model name, classes, feature importance
"""
import joblib
import os
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE, "models", "best_model.joblib")
META_PATH = os.path.join(BASE, "models", "model_meta.joblib")

model = joblib.load(MODEL_PATH)
meta = joblib.load(META_PATH)

RECOMMENDATIONS = {
    "Low": "Your sleep indicators point to low stress. Maintain your current sleep routine, regular activity, and hydration.",
    "Medium": "Moderate stress signals detected. Try 4-7-8 breathing before bed, keep a consistent sleep schedule, and limit screens 1h before sleep.",
    "High": "High stress indicators detected. Prioritize sleep hygiene (fixed bedtime, cool dark room), add 20-30 min of daily exercise, and consider guided relaxation or consulting a professional if it persists.",
}


class SleepRecord(BaseModel):
    Gender: str = Field(..., examples=["Male"])
    Age: int = Field(..., ge=1, le=120, examples=[28])
    Occupation: str = Field(..., examples=["Doctor"])
    Sleep_Duration: float = Field(..., ge=0, le=24, examples=[6.1], description="hours of sleep")
    Quality_of_Sleep: int = Field(..., ge=1, le=10, examples=[6])
    Physical_Activity_Level: int = Field(..., ge=0, le=180, examples=[42])
    BMI_Category: str = Field(..., examples=["Overweight"])
    Blood_Pressure: str = Field(..., examples=["126/83"], description="systolic/diastolic")
    Heart_Rate: int = Field(..., ge=30, le=220, examples=[77])
    Daily_Steps: int = Field(..., ge=0, examples=[4200])
    Sleep_Disorder: str = Field("None", examples=["None"])


app = FastAPI(title="Human Stress Detection API (Sleeping Habits + ML)",
              version="1.0.0")


def to_dataframe(rec: SleepRecord):
    import pandas as pd
    sys_bp, dia_bp = [float(x) for x in rec.Blood_Pressure.split("/")]
    duration = float(rec.Sleep_Duration)
    row = {
        "Gender": rec.Gender,
        "Age": rec.Age,
        "Occupation": rec.Occupation,
        "Sleep Duration": duration,
        "Quality of Sleep": rec.Quality_of_Sleep,
        "Physical Activity Level": rec.Physical_Activity_Level,
        "BMI Category": rec.BMI_Category,
        "Systolic BP": sys_bp,
        "Diastolic BP": dia_bp,
        "Heart Rate": rec.Heart_Rate,
        "Daily Steps": rec.Daily_Steps,
        "Sleep Disorder": rec.Sleep_Disorder or "None",
        "Sleep Quality Ratio": rec.Quality_of_Sleep / duration,
        "Sleep Debt Hours": max(0.0, 8.0 - duration),
    }
    return pd.DataFrame([row])


@app.get("/health")
def health():
    return {"status": "ok", "model": meta["best_model"], "classes": meta["classes"]}


@app.get("/model-info")
def model_info():
    import json
    reports = os.path.join(BASE, "reports", "metrics.json")
    metrics = json.load(open(reports)) if os.path.exists(reports) else {}
    return {"best_model": meta["best_model"], "classes": meta["classes"],
            "test_metrics": metrics.get(meta["best_model"], {}),
            "feature_importance_pct": metrics.get("feature_importance_pct", {})}


@app.post("/predict")
def predict(rec: SleepRecord):
    X = to_dataframe(rec)
    proba = model.predict_proba(X)[0]
    classes = list(model.classes_)
    idx = int(proba.argmax())
    level = classes[idx]
    return {
        "stress_level": level,
        "confidence": round(float(proba[idx]), 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(classes, proba)},
        "recommendation": RECOMMENDATIONS[level],
        "model": meta["best_model"],
    }
