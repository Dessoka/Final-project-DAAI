# User Guide

## 1. Prerequisites

Install:

- Python 3.11
- Docker
- Docker Compose
- Git

## 2. Download Dataset

Download `creditcard.csv` from:

```text
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
```

Place it in:

```text
data/raw/creditcard.csv
```

## 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

## 4. Train the Model

```bash
python model/train.py
```

## 5. Start the API

```bash
uvicorn app.main:app --reload
```

Open:

```text
http://localhost:8000/docs
```

## 6. Run with Docker Compose

```bash
docker compose -f deployment/docker-compose.yml up --build
```

## 7. Health Check

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{
  "status": "ok"
}
```

## 8. Prediction Request

Send a POST request to:

```text
http://localhost:8000/predict
```

The body must include:

- Time
- Amount
- V1 through V28

The response returns:

- `prediction`: 0 or 1
- `label`: legitimate or fraudulent
- `fraud_probability`
- `threshold`

## 9. Troubleshooting

### Model artifact not found

Run:

```bash
python model/train.py
```

### Dataset not found

Make sure the file exists at:

```text
data/raw/creditcard.csv
```

### Docker API starts but prediction fails

Confirm that the trained model artifact exists in:

```text
model/artifacts/fraud_xgboost_pipeline.joblib
```
