from __future__ import annotations

from typing import List
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS: List[str] = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
TARGET_COLUMN = "Class"


def validate_dataframe(df: pd.DataFrame) -> None:
    """Validate that the fraud dataset has the expected columns."""
    missing = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def build_preprocessor() -> ColumnTransformer:
    """Scale Time and Amount while passing PCA variables through unchanged."""
    scale_columns = ["Time", "Amount"]
    passthrough_columns = [f"V{i}" for i in range(1, 29)]

    return ColumnTransformer(
        transformers=[
            ("scaled_numeric", StandardScaler(), scale_columns),
            ("pca_features", "passthrough", passthrough_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
