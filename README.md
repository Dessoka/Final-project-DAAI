# Credit Card Fraud Detection MLOps Pipeline

This repository implements an end-to-end MLOps pipeline for detecting fraudulent credit card transactions using the Kaggle/UCI credit card fraud dataset and an XGBoost binary classifier.

## Project Overview

The goal is to operationalize a fraud detection model with:

- Exploratory data analysis and preprocessing
- XGBoost model training and hyperparameter tuning
- Model evaluation using precision, recall, F1-score, and ROC-AUC
- FastAPI prediction service
- Docker and Docker Compose deployment
- GitHub Actions CI/CD workflow
- Monitoring and retraining strategy
- Technical documentation, user guide, and final report

## Dataset

Dataset: <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>

Place the dataset file here:

```text
data/raw/creditcard.csv
```

The dataset contains anonymized PCA-transformed features `V1` through `V28`, plus `Time`, `Amount`, and `Class`, where:

- `Class = 0`: legitimate transaction
- `Class = 1`: fraudulent transaction

## Repository Structure

```text
credit-card-fraud-mlops/
├── app/                         # FastAPI prediction service
├── model/                       # Training, evaluation, preprocessing
├── pipelines/                   # Retraining pipeline scripts
├── monitoring/                  # Monitoring utilities
├── tests/                       # Unit tests
├── docs/                        # Technical docs and user guide
├── deployment/                  # Dockerfile and Docker Compose
├── report/                      # Final PDF report
├── data/                        # Raw and processed data placeholders
├── .github/workflows/           # CI/CD pipeline
├── requirements.txt
└── README.md
```

## Setup Instructions

### 1. Clone repository

```bash
git clone <your-repository-url>
cd credit-card-fraud-mlops
```

### 2. Create virtual environment

```bash
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add dataset

Download `creditcard.csv` from Kaggle and place it in:

```text
data/raw/creditcard.csv
```

## Train the Model

```bash
python model/train.py
```

This creates:

```text
model/artifacts/fraud_xgboost_pipeline.joblib
model/artifacts/metrics.json
model/artifacts/best_params.json
```

## Evaluate the Model

```bash
python model/evaluate.py
```

## Run API Locally

```bash
uvicorn app.main:app --reload
```

Open Swagger UI:

```text
http://localhost:8000/docs
```

## Example Prediction Request

```bash
curl -X POST "http://localhost:8000/predict" \
-H "Content-Type: application/json" \
-d '{
  "Time": 0,
  "Amount": 149.62,
  "V1": -1.3598071336738,
  "V2": -0.0727811733098497,
  "V3": 2.53634673796914,
  "V4": 1.37815522427443,
  "V5": -0.338320769942518,
  "V6": 0.462387777762292,
  "V7": 0.239598554061257,
  "V8": 0.0986979012610507,
  "V9": 0.363786969611213,
  "V10": 0.0907941719789316,
  "V11": -0.551599533260813,
  "V12": -0.617800855762348,
  "V13": -0.991389847235408,
  "V14": -0.311169353699879,
  "V15": 1.46817697209427,
  "V16": -0.470400525259478,
  "V17": 0.207971241929242,
  "V18": 0.0257905801985591,
  "V19": 0.403992960255733,
  "V20": 0.251412098239705,
  "V21": -0.018306777944153,
  "V22": 0.277837575558899,
  "V23": -0.110473910188767,
  "V24": 0.0669280749146731,
  "V25": 0.128539358273528,
  "V26": -0.189114843888824,
  "V27": 0.133558376740387,
  "V28": -0.0210530534538215
}'
```

## Docker Deployment

```bash
docker compose -f deployment/docker-compose.yml up --build
```

API endpoint:

```text
http://localhost:8000/predict
```

## CI/CD

The workflow in `.github/workflows/ci-cd.yml` runs:

- code checkout
- dependency installation
- unit tests
- Docker image build validation

A staging deployment step is included as a placeholder and can be connected to Render, AWS ECS, Azure Container Apps, GCP Cloud Run, or another deployment target.

## Monitoring and Retraining

Monitoring utilities are located in `monitoring/`. The retraining pipeline is in `pipelines/retrain.py`.

The recommended production strategy is:

1. Log predictions and model confidence.
2. Compare predictions against confirmed fraud labels when labels become available.
3. Monitor precision, recall, F1-score, ROC-AUC, and data drift.
4. Trigger retraining periodically or when performance drops below defined thresholds.
5. Promote the new model only if validation metrics improve or remain acceptable.

## Final Report

The final report is available at:

```text
report/final_report.pdf
```
