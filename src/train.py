"""
Train & evaluate stress-detection models exactly as specified in the thesis:
- Algorithms: Logistic Regression, SVM (RBF), Random Forest, Neural Network (MLP)
- 80/20 stratified split + Stratified 5-fold cross-validation
- Metrics: accuracy, precision, recall, F1 (macro), confusion matrix
- Hyperparameters follow thesis ch.3: RF n_estimators=300, max_depth=15
- Outputs: models/*.joblib, reports/metrics.json, confusion-matrix & feature-importance plots
"""
import json
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import CLASS_NAMES, FEATURE_COLUMNS, get_xy, load_dataset

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "Sleep_health_and_lifestyle_dataset.csv")
MODELS = os.path.join(BASE, "models")
REPORTS = os.path.join(BASE, "reports")
os.makedirs(MODELS, exist_ok=True)
os.makedirs(REPORTS, exist_ok=True)

NUMERIC = ["Age", "Sleep Duration", "Quality of Sleep", "Physical Activity Level",
           "Systolic BP", "Diastolic BP", "Heart Rate", "Daily Steps",
           "Sleep Quality Ratio", "Sleep Debt Hours"]
CATEGORICAL = ["Gender", "Occupation", "BMI Category", "Sleep Disorder"]


def build_pipeline(clf) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("clf", clf)])


def get_models():
    return {
        "LogisticRegression": build_pipeline(LogisticRegression(max_iter=1000, random_state=42)),
        "SVM": build_pipeline(SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)),
        "RandomForest": build_pipeline(
            RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)),
        "NeuralNetwork": build_pipeline(
            MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=800,
                          early_stopping=True, random_state=42)),
    }


def evaluate(name, pipe, X_tr, X_te, y_tr, y_te, results):
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    acc = accuracy_score(y_te, pred)
    prec = precision_score(y_te, pred, average="macro", zero_division=0)
    rec = recall_score(y_te, pred, average="macro", zero_division=0)
    f1 = f1_score(y_te, pred, average="macro", zero_division=0)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_acc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="accuracy", n_jobs=-1)
    results[name] = {
        "test_accuracy": round(float(acc), 4),
        "precision_macro": round(float(prec), 4),
        "recall_macro": round(float(rec), 4),
        "f1_macro": round(float(f1), 4),
        "cv5_mean_accuracy": round(float(cv_acc.mean()), 4),
        "cv5_std": round(float(cv_acc.std()), 4),
        "confusion_matrix": confusion_matrix(y_te, pred, labels=CLASS_NAMES).tolist(),
        "classification_report": classification_report(y_te, pred, labels=CLASS_NAMES, zero_division=0),
    }
    print(f"{name}: acc={acc:.4f} f1={f1:.4f} cv5={cv_acc.mean():.4f}")
    return pipe, pred


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(CLASS_NAMES); ax.set_yticklabels(CLASS_NAMES)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                    color="white" if cm[i][j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
    fig.colorbar(im); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    df = load_dataset(DATA)
    X, y = get_xy(df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"Train {len(X_tr)} / Test {len(X_te)} | class dist: {y_tr.value_counts().to_dict()}")

    results = {}
    fitted = {}
    for name, pipe in get_models().items():
        fitted[name], _ = evaluate(name, pipe, X_tr, X_te, y_tr, y_te, results)

    best = max(results, key=lambda k: results[k]["test_accuracy"])
    print("Best model:", best)

    # feature importance (Random Forest on one-hot space, aggregated back to base features)
    rf = fitted["RandomForest"]
    ohe_names = rf.named_steps["pre"].get_feature_names_out()
    importances = rf.named_steps["clf"].feature_importances_
    agg = {}
    for n, v in zip(ohe_names, importances):
        base = n.split("__", 1)[1].split("_")[0] if n.startswith("cat") else n.split("__", 1)[1]
        agg[base] = agg.get(base, 0.0) + float(v)
    agg = {k: round(v * 100, 1) for k, v in sorted(agg.items(), key=lambda kv: -kv[1])}
    results["feature_importance_pct"] = agg

    fig, ax = plt.subplots(figsize=(7, 5))
    keys = list(agg)[:10][::-1]
    ax.barh(keys, [agg[k] for k in keys], color="seagreen")
    ax.set_xlabel("Importance (%)"); ax.set_title("Random Forest Feature Importance")
    fig.tight_layout(); fig.savefig(os.path.join(REPORTS, "feature_importance.png"), dpi=120)
    plt.close(fig)

    for name, r in results.items():
        if "confusion_matrix" in r:
            plot_confusion(np.array(r["confusion_matrix"]),
                           f"{name} Confusion Matrix",
                           os.path.join(REPORTS, f"confusion_{name}.png"))

    joblib.dump(fitted[best], os.path.join(MODELS, "best_model.joblib"))
    meta = {"best_model": best, "classes": CLASS_NAMES, "features": FEATURE_COLUMNS}
    joblib.dump(meta, os.path.join(MODELS, "model_meta.joblib"))

    with open(os.path.join(REPORTS, "metrics.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print("Saved models + reports.")


if __name__ == "__main__":
    main()
