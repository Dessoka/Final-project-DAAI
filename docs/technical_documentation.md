# Technical Documentation

## 1. Architecture

The system is an MLOps pipeline for credit card fraud detection. It includes:

1. Data ingestion from `data/raw/creditcard.csv`
2. Exploratory analysis and preprocessing
3. XGBoost model training
4. Model evaluation and threshold tuning
5. Model serialization with `joblib`
6. REST API serving through FastAPI
7. Containerized deployment using Docker
8. Orchestration using Docker Compose
9. CI/CD using GitHub Actions
10. Monitoring and retraining strategy

## 2. Dataset

The dataset contains credit card transactions with anonymized PCA-transformed variables `V1` through `V28`, plus `Time`, `Amount`, and `Class`.

The target variable is `Class`:

- `0`: legitimate transaction
- `1`: fraudulent transaction

The dataset is highly imbalanced, so accuracy is not the primary metric.

## 3. Preprocessing

The preprocessing pipeline:

- Validates that all expected columns exist.
- Scales `Time` and `Amount` using `StandardScaler`.
- Passes PCA-transformed variables `V1` to `V28` unchanged.
- Uses stratified train, validation, and test splitting.

No categorical encoding is required because the dataset contains only numeric variables.

## 4. Class Imbalance Strategy

The XGBoost model uses `scale_pos_weight`, computed as:

```text
number of legitimate transactions / number of fraudulent transactions
```

This makes the model pay more attention to the minority fraud class.

## 5. Model

Algorithm: XGBoost binary classifier.

The pipeline performs randomized hyperparameter search across:

- number of estimators
- max depth
- learning rate
- subsampling
- column sampling

The validation set is used to tune the probability threshold for F1-score.

## 6. Evaluation

Metrics:

- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix

Accuracy is intentionally avoided as the main metric because the dataset is highly imbalanced.

## 7. API

Framework: FastAPI

Endpoints:

```text
GET /health
POST /predict
```

The `/predict` endpoint accepts all model features and returns:

- predicted class
- human-readable label
- fraud probability
- threshold used

## 8. Docker Deployment

The Docker image packages:

- FastAPI application
- trained model artifact
- dependencies
- monitoring utilities

Docker Compose exposes the API on port `8000`.

## 9. CI/CD

The GitHub Actions pipeline:

1. Checks out code
2. Installs dependencies
3. Runs tests
4. Builds Docker image
5. Provides a placeholder deployment stage

The deployment stage can be connected to any staging target.

## 10. Monitoring

Recommended production monitoring:

- prediction volume
- class distribution
- fraud probability distribution
- data drift in `Amount`, `Time`, and PCA features
- precision/recall/F1 when labels become available
- latency and API errors

## 11. Retraining

Retraining may be triggered by:

- scheduled interval, such as weekly or monthly
- significant data drift
- recall dropping below threshold
- new labeled fraud cases becoming available

The retraining script is located at:

```text
pipelines/retrain.py
```

## 12. Limitations

- The dataset is historical and anonymized.
- PCA features reduce interpretability.
- Real production fraud systems require live feedback labels.
- Fraud behavior changes over time, so retraining and drift monitoring are important.
