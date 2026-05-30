"""Stable WBF ensemble wrapper.

Use the same arguments as `tools/run_inference_sweep.py`, including
`--prediction-pkls`, `--weights`, and `--wbf-iou-list`.
"""

import runpy
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    runpy.run_path(
        str(REPO_ROOT / "tools" / "run_inference_sweep.py"),
        run_name="__main__",
    )
