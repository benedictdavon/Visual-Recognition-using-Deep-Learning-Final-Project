"""Stable training wrapper.

This preserves the original `train.py` behavior while giving the project a
report-friendly entrypoint under `scripts/`.
"""

import runpy
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    runpy.run_path(str(REPO_ROOT / "train.py"), run_name="__main__")
