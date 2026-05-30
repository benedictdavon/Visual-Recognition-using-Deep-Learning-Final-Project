"""Stable evaluation wrapper."""

import runpy
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    runpy.run_path(str(REPO_ROOT / "test.py"), run_name="__main__")
