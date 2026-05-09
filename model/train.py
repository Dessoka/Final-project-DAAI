from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from preprocess import FEATURE_COLUMNS, TARGET_COLUMN, build_preprocessor, validate_dataframe

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "creditcard.csv"
ARTIFACT_DIR = ROOT / "model" / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "fraud_xgboost_pipeline.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
PARAMS_PATH = ARTIFACT_DIR / "best_params.json"


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Download creditcard.csv from Kaggle and place it there."
        )
    df = pd.read_csv(DATA_PATH)
    validate_dataframe(df)
    return df


def train() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())
    scale_pos_weight = negative_count / max(positive_count, 1)

    pipeline = Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "model",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="aucpr",
                    tree_method="hist",
                    random_state=42,
                    n_jobs=-1,
                    scale_pos_weight=scale_pos_weight,
                ),
            ),
        ]
    )

    param_distributions = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [3, 4, 5],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.8, 1.0],
    }

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_distributions,
        n_iter=10,
        scoring="f1",
        cv=3,
        verbose=1,
        random_state=42,
        n_jobs=-1,
    )

    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    valid_prob = best_model.predict_proba(X_valid)[:, 1]

    # Threshold tuning for fraud detection. F1 is used here because both precision
    # and recall matter for this assignment.
    thresholds = [i / 100 for i in range(5, 96, 5)]
    threshold_scores = []
    for threshold in thresholds:
        pred = (valid_prob >= threshold).astype(int)
        threshold_scores.append((threshold, f1_score(y_valid, pred, zero_division=0)))

    best_threshold, best_valid_f1 = max(threshold_scores, key=lambda item: item[1])

    test_prob = best_model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= best_threshold).astype(int)

    metrics = {
        "best_threshold": best_threshold,
        "validation_f1": best_valid_f1,
        "test_precision": precision_score(y_test, test_pred, zero_division=0),
        "test_recall": recall_score(y_test, test_pred, zero_division=0),
        "test_f1": f1_score(y_test, test_pred, zero_division=0),
        "test_roc_auc": roc_auc_score(y_test, test_prob),
        "confusion_matrix": confusion_matrix(y_test, test_pred).tolist(),
        "classification_report": classification_report(y_test, test_pred, zero_division=0),
    }

    artifact = {
        "pipeline": best_model,
        "threshold": best_threshold,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "metrics": metrics,
    }

    joblib.dump(artifact, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    PARAMS_PATH.write_text(json.dumps(search.best_params_, indent=2), encoding="utf-8")

    print(f"Saved model artifact to {MODEL_PATH}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    train()
