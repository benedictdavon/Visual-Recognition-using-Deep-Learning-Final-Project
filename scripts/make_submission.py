"""Stable submission-generation wrapper.

This wrapper delegates to the inference sweep script because submission
generation is intentionally coupled to score/max-per-image/dilation settings.
"""

import runpy
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    runpy.run_path(
        str(REPO_ROOT / "tools" / "run_inference_sweep.py"),
        run_name="__main__",
    )
