from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "model" / "artifacts" / "fraud_xgboost_pipeline.joblib"


@lru_cache(maxsize=1)
def load_model_artifact() -> Dict[str, Any]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {MODEL_PATH}. Run python model/train.py first."
        )
    return joblib.load(MODEL_PATH)
