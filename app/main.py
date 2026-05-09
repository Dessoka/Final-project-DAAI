from __future__ import annotations

import pandas as pd
from fastapi import FastAPI, HTTPException

from app.model_loader import load_model_artifact
from app.schemas import PredictionResponse, Transaction

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="FastAPI service for XGBoost fraud prediction.",
    version="1.0.0",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: Transaction) -> PredictionResponse:
    try:
        artifact = load_model_artifact()
        feature_columns = artifact["feature_columns"]
        threshold = float(artifact["threshold"])
        pipeline = artifact["pipeline"]

        row = pd.DataFrame([transaction.model_dump()])[feature_columns]
        probability = float(pipeline.predict_proba(row)[:, 1][0])
        prediction = int(probability >= threshold)

        return PredictionResponse(
            prediction=prediction,
            label="Fraudulent Transaction" if prediction == 1 else "Legitimate Transaction",
            fraud_probability=probability,
            threshold=threshold,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
