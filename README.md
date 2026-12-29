# Human Stress Detection Based on Sleeping Habits Using Machine Learning

Full working implementation of the thesis pipeline, tested on the real
**Sleep Health and Lifestyle Dataset** (374 records, Kaggle, included in `data/`).

## What it does
Predicts a person's stress level (**Low / Medium / High**) from sleep habits:
sleep duration, sleep quality, physical activity, heart rate, blood pressure,
daily steps, sleep disorder, plus engineered features (sleep quality ratio,
sleep debt hours). Stress mapping follows the thesis: 3–4 = Low, 5–6 = Medium,
7–8 = High.

## Algorithms (exactly as the thesis specifies)
| Model | Test Accuracy | F1 (macro) | 5-fold CV |
|---|---|---|---|
| Logistic Regression | 96.0% | 0.958 | 95.7% |
| **SVM (RBF) — best** | **98.7%** | **0.986** | 97.3% |
| Random Forest (n=300, depth=15) | 97.3% | 0.972 | 98.3% |
| Neural Network (128-64 MLP) | 89.3% | 0.889 | 91.0% |

Evaluation: 80/20 stratified split, Stratified 5-fold CV, accuracy / precision /
recall / F1 / confusion matrices — all in `reports/metrics.json` and PNG charts.
The thesis target of >92% accuracy is exceeded.

## Project structure
```
stress-detector/
├── data/Sleep_health_and_lifestyle_dataset.csv   # real dataset (374 rows)
├── src/
│   ├── preprocess.py      # feature engineering + stress-class mapping
│   ├── train.py           # trains LR/SVM/RF/NN, CV, plots, saves best model
│   └── app.py             # FastAPI prediction service (POST /predict)
├── models/                # best_model.joblib + metadata (saved by train.py)
├── reports/               # metrics.json, confusion matrices, feature importance
└── requirements.txt
```

## Run it
```bash
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt

# 1) train + evaluate + save best model (reproduces all metrics)
./venv/bin/python src/train.py

# 2) start the prediction API
./venv/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8000 --app-dir src
# (run from repo root: uvicorn src.app:app if src is a package)

# 3) predict
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "Gender":"Male","Age":28,"Occupation":"Doctor","Sleep_Duration":5.9,
  "Quality_of_Sleep":4,"Physical_Activity_Level":30,"BMI_Category":"Obese",
  "Blood_Pressure":"140/90","Heart_Rate":85,"Daily_Steps":3000,
  "Sleep_Disorder":"Insomnia"}'
# -> {"stress_level":"High","confidence":0.98,...,"recommendation":"..."}
```

## API endpoints
- `GET /health` — model status
- `GET /model-info` — best model, test metrics, feature importance
- `POST /predict` — JSON sleep record → stress level + confidence + personalized recommendation

## Verified test results (real run)
- API health: `{"status":"ok","model":"SVM"}`
- Insomnia/short-sleep profile → **High stress (98.1%)**
- Healthy 7.9h-sleep profile → **Low stress (98.7%)**
- Confusion matrices + feature-importance chart in `reports/`
