from __future__ import annotations

import json
from pathlib import Path

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"


def main() -> None:
    if not METRICS_PATH.exists():
        raise FileNotFoundError("Run python model/train.py before evaluation.")
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
