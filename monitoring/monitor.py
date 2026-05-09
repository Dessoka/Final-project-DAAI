from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any

LOG_PATH = Path(__file__).resolve().parent / "prediction_log.jsonl"


def log_prediction(payload: Dict[str, Any], response: Dict[str, Any]) -> None:
    """Append prediction records for later monitoring and drift analysis."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "payload": payload,
        "response": response,
    }
    with LOG_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")
