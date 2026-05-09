from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_retraining() -> None:
    """Run the retraining pipeline.

    In production, this script can be scheduled by cron, GitHub Actions,
    Airflow, Prefect, or another orchestration tool.
    """
    subprocess.run([sys.executable, str(ROOT / "model" / "train.py")], check=True)


if __name__ == "__main__":
    run_retraining()
