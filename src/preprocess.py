"""
Data preprocessing for Human Stress Detection Based on Sleeping Habits (ML).

Implements the thesis pipeline:
- load real Sleep Health & Lifestyle dataset (374 records)
- parse Blood Pressure into systolic / diastolic
- derive sleep-derived features (sleep efficiency proxy, sleep debt, activity index)
- binarize categoricals
- map numeric stress (1-10 scale, here 3-8) into Low / Medium / High
  exactly as the thesis defines: Low=3-4, Medium=5-6, High=7-8
"""
import numpy as np
import pandas as pd

RANDOM_STATE = 42

FEATURE_COLUMNS = [
    "Gender", "Age", "Occupation", "Sleep Duration", "Quality of Sleep",
    "Physical Activity Level", "BMI Category", "Systolic BP", "Diastolic BP",
    "Heart Rate", "Daily Steps", "Sleep Disorder",
    "Sleep Quality Ratio", "Sleep Debt Hours",
]

CLASS_NAMES = ["Low", "Medium", "High"]


def stress_to_class(level: float) -> str:
    """Thesis mapping: Low=3-4, Medium=5-6, High=7-8 (on the 1-10 scale)."""
    if level <= 4:
        return "Low"
    elif level <= 6:
        return "Medium"
    return "High"


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    for col in ("Gender", "Occupation", "BMI Category", "Sleep Disorder"):
        df[col] = df[col].astype(str).str.strip()

    # Blood Pressure "126/83" -> systolic / diastolic
    bp = df["Blood Pressure"].str.split("/", expand=True).astype(float)
    df["Systolic BP"] = bp[0]
    df["Diastolic BP"] = bp[1]
    df = df.drop(columns=["Blood Pressure"])

    # Derived sleep features (thesis: efficiency / debt proxies)
    df["Sleep Quality Ratio"] = df["Quality of Sleep"] / df["Sleep Duration"]
    df["Sleep Debt Hours"] = (8.0 - df["Sleep Duration"]).clip(lower=0)

    # Missing-value handling ("None" for Sleep Disorder means no disorder)
    df["Sleep Disorder"] = df["Sleep Disorder"].replace({"None": "None", "nan": "None"})

    df["StressClass"] = df["Stress Level"].apply(stress_to_class)
    return df


def get_xy(df: pd.DataFrame):
    X = df[FEATURE_COLUMNS]
    y = df["StressClass"]
    return X, y
