#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-kaggle_wheels_upload/wheels}"
mkdir -p "$OUT_DIR"

echo "Writing wheels to: $OUT_DIR"

python - <<'PY'
import platform
import sys

try:
    import torch
    torch_version = torch.__version__
    torch_cuda = torch.version.cuda
except Exception as e:
    torch_version = f"not importable: {e}"
    torch_cuda = "unknown"

print("Python:", sys.version)
print("Platform:", platform.platform())
print("Torch:", torch_version)
print("Torch CUDA:", torch_cuda)
PY

python -m pip install -U pip wheel setuptools

# Pip bootstrap wheels for /usr/bin/python3.10 on Kaggle
python -m pip download \
  --dest "$OUT_DIR" \
  --only-binary=:all: \
  pip==22.0.2 \
  setuptools \
  wheel

# Clean problematic / stale wheels
rm -f "$OUT_DIR"/mmcv-2.0.0*.whl
rm -f "$OUT_DIR"/numpy-2*.whl
rm -f "$OUT_DIR"/*.tar.gz
rm -f "$OUT_DIR"/*.zip

# Core + OpenMMLab Python deps
python -m pip download \
  --dest "$OUT_DIR" \
  --only-binary=:all: \
  numpy==1.26.4 \
  packaging \
  pyyaml \
  matplotlib \
  scipy \
  six \
  einops \
  addict \
  rich \
  termcolor \
  tqdm \
  yapf==0.40.1 \
  shapely \
  terminaltables \
  mat4py \
  modelindex \
  ensemble-boxes \
  pycocotools \
  opencv-python-headless \
  mmengine==0.7.4 \
  mmdet==3.0.0 \
  mmpretrain==1.0.0rc8

# PyTorch CUDA 11.8 wheels, no deps because we collect deps manually below
python -m pip download \
  --dest "$OUT_DIR" \
  --no-deps \
  --index-url https://download.pytorch.org/whl/cu118 \
  torch==2.0.1 \
  torchvision==0.15.2

# PyTorch runtime deps
python -m pip download \
  --dest "$OUT_DIR" \
  --only-binary=:all: \
  --no-deps \
  triton==2.0.0

python -m pip download \
  --dest "$OUT_DIR" \
  --only-binary=:all: \
  filelock \
  typing-extensions \
  sympy \
  networkx \
  jinja2 \
  MarkupSafe \
  requests \
  charset-normalizer \
  idna \
  urllib3 \
  certifi \
  mpmath \
  cmake==3.25.0 \
  pillow

# lit 15.0.7 may download as .tar.gz, so build a wheel explicitly
python -m pip wheel \
  --wheel-dir "$OUT_DIR" \
  --no-deps \
  lit==15.0.7

rm -f "$OUT_DIR"/lit-*.tar.gz

# Official OpenMMLab mmcv wheel for CUDA 11.8 + torch 2.0.x
python -m pip download \
  --dest "$OUT_DIR" \
  --no-deps \
  -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/index.html \
  mmcv==2.0.0

# Keep only wheels in the wheelhouse
find "$OUT_DIR" -type f ! -name "*.whl" -delete

python - <<'PY' "$OUT_DIR"
from pathlib import Path
import sys
import zipfile

out_dir = Path(sys.argv[1])

required = [
    "numpy-1.26.4*.whl",
    "torch-2.0.1+cu118-cp310-cp310-linux_x86_64.whl",
    "torchvision-0.15.2+cu118-cp310-cp310-linux_x86_64.whl",
    "triton-2.0.0*.whl",
    "lit-15.0.7*.whl",
    "mmcv-2.0.0*cp310*.whl",
    "mmengine-0.7.4*.whl",
    "mmdet-3.0.0*.whl",
    "mmpretrain-1.0.0rc8*.whl",
    "packaging-*.whl",
    "pyyaml-*.whl",
    "pip-22.0.2*.whl",
    "setuptools-*.whl",
    "wheel-*.whl",
]

missing = [pattern for pattern in required if not list(out_dir.glob(pattern))]
if missing:
    raise SystemExit(f"Missing required wheels: {missing}")

bad_numpy = list(out_dir.glob("numpy-2*.whl"))
if bad_numpy:
    raise SystemExit(f"Bad NumPy 2 wheels found: {[p.name for p in bad_numpy]}")

bad_mmcv = [
    p for p in out_dir.glob("mmcv-2.0.0*.whl")
    if "manylinux" not in p.name
]
if bad_mmcv:
    raise SystemExit(
        "Looks like a locally built mmcv wheel is still present. "
        f"Remove it: {[p.name for p in bad_mmcv]}"
    )

bad_names = [p.name for p in out_dir.rglob("*") if "&" in p.name]
if bad_names:
    raise SystemExit(f"Invalid Kaggle filenames containing &: {bad_names}")

for whl in out_dir.glob("*.whl"):
    try:
        with zipfile.ZipFile(whl) as zf:
            bad_inside = [name for name in zf.namelist() if "&" in name]
            if bad_inside:
                raise SystemExit(f"Invalid '&' filename inside {whl.name}: {bad_inside[:5]}")
    except zipfile.BadZipFile:
        raise SystemExit(f"Invalid wheel zip file: {whl}")

print("Wheelhouse is ready.")
print("Wheel count:", len(list(out_dir.glob("*.whl"))))
for wheel in sorted(out_dir.glob("*.whl")):
    print(" -", wheel.name)
PY