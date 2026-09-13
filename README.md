# HuBMAP - Hacking the Human Vasculature: Instance Segmentation Final Project

> Canonical portfolio entry point: [NYCU Visual Recognition using Deep Learning 2026](https://github.com/benedictdavon/nycu-visual-recognition-using-deep-learning-2026/tree/master/final-hubmap-instance-segmentation). This repository is the historical standalone project snapshot.

This repository contains a Visual Recognition Using Deep Learning final project
on instance segmentation of microvascular structures in human kidney histology
images. The project focuses on reproducing, organizing, and analyzing a strong
competition-style inference pipeline rather than designing a model from scratch.

## Course / Project Context

- Course: Visual Recognition Using Deep Learning
- Task: instance segmentation of microvascular structures in human kidney
  histology image tiles
- Main objective: generate instance-level vessel masks suitable for Kaggle
  submission
- Project focus: competition-style inference, ensembling, post-processing,
  controlled ablation experiments, and repository cleanup

## Acknowledgement / Original Source Credit

This repository is based on and adapted from the 1st-place solution repository
by `tascj` for the Kaggle competition "HuBMAP - Hacking the Human Vasculature":

https://github.com/tascj/kaggle-hubmap-hacking-the-human-vasculature

The original competition write-up is available here:

https://www.kaggle.com/competitions/hubmap-hacking-the-human-vasculature/writeups/tascj-1st-place-solution

This project is an educational reproduction and adaptation for coursework
purposes. All credit for the original competition-winning solution design
belongs to the original author(s). Our work focuses on understanding,
organizing, reproducing, and experimentally analyzing the inference pipeline.

Please also refer to the original repository license. This adapted repository
should preserve the original license notice where applicable.

## Task Overview

The HuBMAP - Hacking the Human Vasculature competition asks participants to
detect and segment blood vessel instances in human kidney histology images.

- Input: human kidney histology image tiles
- Output: instance-level segmentation masks for vessels
- Submitted class: `blood_vessel`
- Main difficulty: vessels are small, dense, visually similar, and often close
  together
- Technical challenge: the model must localize objects accurately while also
  separating neighboring vessel instances

This makes the task more difficult than semantic segmentation alone: a correct
submission must identify individual object instances and encode each predicted
mask separately.

### Evaluation Metric

The Kaggle leaderboard evaluates the submitted instance masks using an
IoU-based segmentation metric with an IoU threshold of `0.6`. This means the
final score is sensitive not only to detecting vessels, but also to accurately
separating nearby instances and preserving mask boundaries. This is one reason
post-processing choices such as WBF thresholding and dilation can strongly
affect the result.

## Method Overview

The final working pipeline is an inference and post-processing ensemble:

```text
test histology image
  -> individual model inference
  -> prediction PKL files with boxes, scores, labels, and sometimes masks
  -> Weighted Boxes Fusion (WBF)
  -> Mask R-CNN mask generation for fused boxes
  -> score/max-per-image filtering and optional dilation
  -> Kaggle submission CSV encoding
```

The model families used by the final inference assets include:

- RTMDet-style models: `r0i`, `r1i`
- Swin/RTMDet-style variants: `s0i`, `s1i`, `sb0i`, `sb1i`
- YOLOX variants: `y0i`, `y1i`
- Mask R-CNN variants: `m0i`, `m1i`

Weighted Boxes Fusion is used to combine box predictions from multiple models.
Because fused boxes do not carry instance masks, a Mask R-CNN model is then used
as a high-resolution mask generator for the fused boxes.

## Final Best Configuration

The best confirmed setting from controlled Kaggle submissions is:

| Setting | Value |
| --- | --- |
| WBF members | `r0i`, `r1i`, `s0i`, `s1i`, `sb0i`, `sb1i`, `y0i`, `y1i`, `m0i`, `m1i` |
| WBF IoU | `0.70` |
| Score threshold | `0.001` |
| `max_per_img` | `300` |
| Dilation | `0` / no dilation |
| Mask generator | `m1i` Mask R-CNN |
| Mask input size | `1440` |
| Final submitted class | `blood_vessel` |
| Best confirmed Kaggle score | Private `0.591` / Public `0.312` |

Note: the notebook exposes sweep variables and may default to a broader sweep
or a smaller enabled model list. For the best confirmed result, ensure the full
10-model WBF member list is enabled and the mask generator checkpoint is
`final_ckpth/m1i.pth` with config `final_configs/m0i.py`.

## Experiment Summary

The main findings from our controlled inference experiments were:

- The complete 10-model WBF ensemble performed best.
- WBF IoU `0.70` was better than `0.65`, `0.75`, and `0.80`.
- Small score threshold changes such as `0.0005` and `0.002` did not
  meaningfully improve the result.
- Removing YOLOX members (`y0i` or `y1i`) slightly hurt performance.
- `m1i` was a better final mask generator than `m0i`.
- Dilation was harmful for this dense instance segmentation task; dilation `4`
  was especially poor.
- Further gains are more likely from training a genuinely useful additional
  model than from small inference hyperparameter sweeps.

## Repository Structure

The repository keeps the original competition-style entrypoints while adding a
cleaner modular layer under `src/`.

```text
hubmap-final-project/
  configs/                MMDetection configs and config notes
  custom_modules/         Custom MMDetection modules used by the configs
  data/                   Local dataset location, git-ignored except README
  docker/                 Dockerfile for local MMDetection/CUDA environment
  docs/                   Project notes, experiments, reproduction docs
  final_configs/          Final inference configs for provided checkpoints
  final_ckpth/            Local final checkpoints, git-ignored
  hubmap_modules/         Compatibility import module for final configs
  kaggle_assets_upload/   Local Kaggle Dataset package for code/checkpoints
  kaggle_kernel/          Kaggle notebook package and kernel metadata
  kaggle_wheels_upload/   Offline wheel dataset package for Kaggle
  notebooks/              Local notebook version of the submission workflow
  outputs/                Generated PKLs, summaries, and submissions
  scripts/                Report-friendly wrapper entrypoints
  src/                    Refactored reusable helper modules
  tools/                  Training, inference, data, and checkpoint utilities
  train.py                Original MMDetection training entrypoint
  test.py                 Original MMDetection test/evaluation entrypoint
```

Important refactored modules:

- `src/inference/predictions.py`: prediction loading, normalization, mask
  decoding, and image metadata helpers
- `src/ensemble/wbf.py`: Weighted Boxes Fusion helper
- `src/submission/formatter.py`: Kaggle mask encoding, CSV generation,
  validation, and summary statistics
- `src/submission/variants.py`: deterministic sweep variant naming
- `src/utils/cli.py`: comma-separated CLI parsing helpers
- `src/utils/paths.py`: path validation helpers

The original script paths remain valid. The wrappers in `scripts/` call the
same underlying logic and are provided to make the project easier to present.

## Setup Instructions

### Recommended Local Setup: Docker

The repository includes a Dockerfile based on:

```text
nvcr.io/nvidia/pytorch:23.05-py3
```

The Docker image installs:

- Python 3.10 environment from the NVIDIA PyTorch container
- PyTorch 2.0.0
- CUDA-enabled `mmcv==2.0.0`
- `mmengine==0.7.4`
- `mmdet==3.0.0`
- `mmpretrain==1.0.0rc8`
- `ensemble-boxes`, `pycocotools`, OpenCV, and supporting packages

Build the Docker image from WSL/Linux:

```bash
cd ~/hubmap-final-project
bash .dev_scripts/build.sh
```

Building `mmcv` with CUDA ops can take a long time. This is expected.

Start the container:

```bash
cd ~/hubmap-final-project
export CODE_DIR="$PWD"
export DATA_DIR="$PWD/data"
bash .dev_scripts/start.sh 0
```

Inside the container:

```bash
cd /workspace
python -c "import torch, mmcv, mmengine, mmdet, mmpretrain; print('env ok')"
```

If you are not using this Docker image, please adjust the environment according
to the original competition repository and your local CUDA/MMDetection setup.
The most important requirement is that `mmcv` must be built or installed with
CUDA ops enabled, otherwise CUDA NMS can fail.

## Data and Checkpoints

Large data files, checkpoints, prediction PKLs, generated outputs, Kaggle
dataset bundles, and work directories should not be committed to git.

Expected local data layout:

```text
data/
  train/
  test/
  polygons.jsonl
  sample_submission.csv
  dtrain0i.json
  dval0i.json
  dtrain1i.json
  dval1i.json
  dtrain_dataset2.json
  dtrain_dataset2_dropdup.json
  dtrainval.json
  tile_meta.csv
  wsi_meta.csv
```

See `data/README.md` for a shorter data directory note.

Expected final checkpoint/config layout:

```text
final_configs/
  m0i.py
  r0i.py
  s0i.py
  sb0i.py
  y0i.py

final_ckpth/
  m0i.pth
  m1i.pth
  r0i.pth
  r1i.pth
  s0i.pth
  s1i.pth
  sb0i.pth
  sb1i.pth
  y0i.pth
  y1i.pth
```

The final checkpoints are large and are intentionally ignored by git. In this
project workflow they are packaged for Kaggle through `kaggle_assets_upload/`.

## Data Preparation

If starting from raw competition annotation files, run inside Docker:

```bash
cd /workspace
python tools/prepare_data.py
python tools/drop_duplicates.py
```

These scripts expect the source files under `data/` and produce the COCO-style
annotation JSON files used by the configs.

## How to Run Inference Locally

All commands below should be run inside the Docker container from `/workspace`
unless noted otherwise.

### 1. Single-Model Inference / Submission Sweep

Example for `r0i`:

```bash
python tools/run_inference_sweep.py \
  --config final_configs/r0i.py \
  --checkpoint final_ckpth/r0i.pth \
  --test-dir data/test \
  --sample-submission data/sample_submission.csv \
  --output-dir outputs/final_r0i_sweep \
  --score-thr-list 0.001 \
  --max-per-img-list 300 \
  --dilate-iters-list 0
```

This writes:

```text
outputs/final_r0i_sweep/baseline_predictions.pkl
outputs/final_r0i_sweep/submission_dilate0.csv
outputs/final_r0i_sweep/submission.csv
outputs/final_r0i_sweep/sweep_summary.csv
outputs/final_r0i_sweep/sweep_summary.json
```

The wrapper command is equivalent:

```bash
python scripts/infer.py [same arguments as tools/run_inference_sweep.py]
```

### 2. Generate Prediction PKLs For All Final Models

The config/checkpoint mapping is:

| Model | Config | Checkpoint |
| --- | --- | --- |
| `r0i` | `final_configs/r0i.py` | `final_ckpth/r0i.pth` |
| `r1i` | `final_configs/r0i.py` | `final_ckpth/r1i.pth` |
| `s0i` | `final_configs/s0i.py` | `final_ckpth/s0i.pth` |
| `s1i` | `final_configs/s0i.py` | `final_ckpth/s1i.pth` |
| `sb0i` | `final_configs/sb0i.py` | `final_ckpth/sb0i.pth` |
| `sb1i` | `final_configs/sb0i.py` | `final_ckpth/sb1i.pth` |
| `y0i` | `final_configs/y0i.py` | `final_ckpth/y0i.pth` |
| `y1i` | `final_configs/y0i.py` | `final_ckpth/y1i.pth` |
| `m0i` | `final_configs/m0i.py` | `final_ckpth/m0i.pth` |
| `m1i` | `final_configs/m0i.py` | `final_ckpth/m1i.pth` |

Run the single-model command for each row, changing `--output-dir` to a unique
folder such as `outputs/r0i`, `outputs/r1i`, and so on. Each output folder
should contain `baseline_predictions.pkl`.

### 3. 10-Model WBF Ensemble With `m1i` Mask Generator

After generating the ten PKLs, run:

```bash
python tools/run_inference_sweep.py \
  --config final_configs/m0i.py \
  --checkpoint final_ckpth/m1i.pth \
  --test-dir data/test \
  --sample-submission data/sample_submission.csv \
  --prediction-pkls outputs/r0i/baseline_predictions.pkl,outputs/r1i/baseline_predictions.pkl,outputs/s0i/baseline_predictions.pkl,outputs/s1i/baseline_predictions.pkl,outputs/sb0i/baseline_predictions.pkl,outputs/sb1i/baseline_predictions.pkl,outputs/y0i/baseline_predictions.pkl,outputs/y1i/baseline_predictions.pkl,outputs/m0i/baseline_predictions.pkl,outputs/m1i/baseline_predictions.pkl \
  --weights 2,2,1,1,1,1,1,1,1,1 \
  --wbf-iou-list 0.70 \
  --score-thr-list 0.001 \
  --max-per-img-list 300 \
  --dilate-iters-list 0 \
  --mask-input-size 1440 \
  --output-dir outputs/final_wbf_sweep
```

Final local submission:

```text
outputs/final_wbf_sweep/submission.csv
```

The wrapper command is equivalent:

```bash
python scripts/ensemble.py [same arguments as tools/run_inference_sweep.py]
```

### 4. Notebook Workflow

Local notebook:

```text
notebooks/hubmap_submission_sweep.ipynb
```

Kaggle notebook package:

```text
kaggle_kernel/hubmap_submission_sweep.ipynb
kaggle_kernel/kernel-metadata.json
```

The notebook exposes these important variables:

- `MODEL_RUNS`
- `OPTIONAL_MODEL_RUNS`
- `WBF_MASK_MODEL`
- `WBF_IOU_LIST`
- `SCORE_THR_LIST`
- `MAX_PER_IMG_LIST`
- `DILATE_ITERS_LIST`
- `MASK_INPUT_SIZE`
- `SELECTED_SUBMISSION`

For the best confirmed result, enable `m0i` and `m1i` as WBF members and set:

```python
WBF_MASK_MODEL = dict(name='m1i_mask', config='m0i.py', checkpoint='m1i.pth')
WBF_IOU_LIST = '0.70'
SCORE_THR_LIST = '0.001'
MAX_PER_IMG_LIST = '300'
DILATE_ITERS_LIST = '0'
MASK_INPUT_SIZE = '1440'
```

## Kaggle Packaging And Offline Submission

Kaggle submissions usually run with internet disabled, so this repo uses two
private Kaggle Datasets:

- `davonmartono/hubmap-final-project-assets`
- `davonmartono/hubmap-offline-wheels`

The Kaggle kernel metadata already references both datasets:

```text
kaggle_kernel/kernel-metadata.json
```

### 1. Prepare Final Project Assets Dataset

The asset upload folder should contain:

```text
kaggle_assets_upload/
  dataset-metadata.json
  tools/
  custom_modules/
  hubmap_modules/
  final_configs/
  final_ckpth/
```

To rebuild the asset folder from the current repo:

```bash
cd ~/hubmap-final-project
mkdir -p kaggle_assets_upload
rsync -a --exclude='__pycache__/' tools custom_modules hubmap_modules final_configs final_ckpth kaggle_assets_upload/
```

The metadata file should already exist:

```text
kaggle_assets_upload/dataset-metadata.json
```

Create the dataset the first time:

```bash
kaggle datasets create -p kaggle_assets_upload -r zip
```

Version/update the dataset after changes:

```bash
kaggle datasets version -p kaggle_assets_upload -m "update final project assets" -r zip
```

### 2. Build Offline Wheels Dataset

The offline wheel folder is:

```text
kaggle_wheels_upload/
  dataset-metadata.json
  requirements-offline.txt
  wheels/
```

Build/populate the wheelhouse from inside the Docker container:

```bash
cd /workspace
bash tools/build_offline_wheelhouse.sh /workspace/kaggle_wheels_upload/wheels
```

This downloads or builds the wheels needed by the Kaggle notebook, including:

- `torch==2.0.1+cu118`
- `torchvision==0.15.2+cu118`
- `mmcv==2.0.0`
- `mmengine==0.7.4`
- `mmdet==3.0.0`
- `mmpretrain==1.0.0rc8`
- `ensemble-boxes`
- `pycocotools`

Check the wheelhouse:

```bash
find kaggle_wheels_upload/wheels -name "*.whl" | wc -l
```

Create the wheels dataset the first time:

```bash
kaggle datasets create -p kaggle_wheels_upload -r zip
```

Version/update the wheels dataset:

```bash
kaggle datasets version -p kaggle_wheels_upload -m "update offline wheels" -r zip
```

### 3. Push The Kaggle Notebook

The Kaggle kernel package is:

```text
kaggle_kernel/
  hubmap_submission_sweep.ipynb
  kernel-metadata.json
  README.md
```

Push the notebook:

```bash
kaggle kernels push -p kaggle_kernel
```

The kernel metadata sets:

- GPU enabled
- internet disabled
- competition source: `hubmap-hacking-the-human-vasculature`
- dataset sources:
  - `davonmartono/hubmap-final-project-assets`
  - `davonmartono/hubmap-offline-wheels`

After the Kaggle notebook runs successfully, the required submission file is:

```text
/kaggle/working/submission.csv
```

## Training Utilities

Original training entrypoint:

```bash
python train.py configs/r0.py --amp
```

Wrapper:

```bash
python scripts/train.py configs/r0.py --amp
```

Controlled fold/EMA diversity experiment:

```bash
python tools/train_r0_fold.py \
  --fold 1 \
  --seed 3407 \
  --config configs/r0.py \
  --data-root data \
  --work-dir work_dirs/exp02_r0_fold1_seed3407 \
  --amp \
  --batch-size 4 \
  --num-workers 2 \
  --save-interval 5000 \
  --no-val
```

Training experiments are documented in more detail in `docs/EXPERIMENTS.md`.

## Additional Mask R-CNN Training Attempts

In addition to the final inference pipeline, we also implemented two levels of
Swin-S Mask R-CNN training experiments. These experiments were intended to
explore whether an additional mask-based ensemble member could improve the final
submission.

### Exp03: Configurable Swin-S Mask R-CNN Experiment

`tools/train_maskrcnn_experiment.py` is a flexible experimental launcher that
can switch between ResNet-based and Swin-S-based Mask R-CNN models.

For example, using:

```bash
python tools/train_maskrcnn_experiment.py \
  --model-type mask_rcnn \
  --backbone-type swin_s \
  --pretrained strongest \
  --image-size 1440 \
  --fold 0 \
  --seed 3407 \
  --data-root data \
  --work-dir work_dirs/exp03_swin_s_1440_fold0_seed3407_pretrained \
  --batch-size 1 \
  --num-workers 2 \
  --max-iters 40000 \
  --val-interval 5000 \
  --save-interval 5000 \
  --amp
```

builds a Swin-S Mask R-CNN experiment initialized from a COCO-pretrained Swin-S
Mask R-CNN checkpoint.

However, this experiment is intentionally simplified compared with the original
`m0.py` / `m1i` Mask R-CNN family:

- It does not use the `MultiEMADetector` wrapper.
- It does not maintain multiple EMA models.
- It uses a normal validation loop instead of `MultiEMAValLoop`.
- It uses a generic configurable training pipeline.
- It directly resizes images to the selected image size, such as `1024` or
  `1440`.
- It uses simplified augmentations such as random flipping and
  rotate-scale-crop.
- It does not exactly preserve the original `m0.py` augmentation recipe.
- It was designed for controlled experimentation and local 8GB GPU
  practicality.

Therefore, Exp03 is useful as a configurable experimental scaffold, but it
should not be described as the closest reproduction of the original `m1i`
checkpoint.

### Exp04: m0-Recipe Swin-S MultiEMA Mask R-CNN

`tools/train_m0_recipe_ema.py` is the closer reproduction-oriented
implementation. It starts from `configs/m0.py`, which follows the Swin-S
Mask R-CNN family used by the original solution.

This recipe includes:

- Swin Transformer backbone.
- `embed_dims=96`.
- `depths=[2, 2, 18, 2]`.
- `num_heads=[3, 6, 12, 24]`.
- FPN input channels `[96, 192, 384, 768]`.
- COCO-pretrained Swin-S Mask R-CNN initialization.
- `MultiEMADetector`.
- EMA momentums `[0.001, 0.0005, 0.00025]`.
- `MultiEMAHook`.
- `MultiEMAValLoop`.
- Original-style `m0.py` augmentations.
- Dataset1:dataset2 sampling ratio of `3:5`.

The main differences from the original recipe are practical adaptations for
local hardware:

- Supports `batch_size=1` for 8GB GPUs.
- Adds gradient accumulation through `--accumulative-counts`.
- Uses `SourceRatioConcatSampler` when the batch size is too small for
  `GroupMultiSourceSampler`.
- Patches validation/inference settings to `score_thr=0.001` and
  `max_per_img=300` to match the final inference comparison setup.
- Adds progress bar support.
- Adds optional speed/memory flags such as `--no-backbone-checkpointing`,
  `--pin-memory`, and `--cudnn-benchmark`.

Example command:

```bash
python tools/train_m0_recipe_ema.py \
  --config configs/m0.py \
  --fold 0 \
  --seed 3407 \
  --data-root data \
  --work-dir work_dirs/exp04_m0_recipe_swin_s_ema_fold0_seed3407 \
  --image-size 1280 \
  --batch-size 1 \
  --num-workers 2 \
  --accumulative-counts 8 \
  --amp
```

In short:

| Experiment | Purpose | Fidelity to original `m0/m1` family |
| --- | --- | --- |
| Exp03 Swin-S Mask R-CNN | Flexible configurable experiment | Lower |
| Exp04 m0 Swin-S MultiEMA | Closer reproduction of original m0-style recipe | Higher |

At the current stage, this repository implements a Swin-S Mask R-CNN training
path, but it does not include a Swin-X Mask R-CNN implementation.

## Results

Best confirmed result from controlled Kaggle submissions:

| Configuration | Private | Public |
| --- | ---: | ---: |
| Baseline | `0.564` | `0.314` |
| 10-model WBF, IoU `0.70`, no dilation, `m1i` mask generator | `0.591` | `0.312` |
| Dilation `4` | `0.069` | `0.286` |

Important ablations:

| Change | Finding |
| --- | --- |
| WBF IoU `0.65`, `0.75`, `0.80` | Worse than `0.70` |
| Score threshold `0.0005` or `0.002` | Tied best private score but did not improve |
| `max_per_img=500` | Tied best private score but did not improve |
| `m0i` mask generator | Worse than `m1i` |
| Removing `y0i` or `y1i` | Slightly hurt performance |
| Dilation | Harmful, especially large dilation |

These results are from our controlled Kaggle submissions and should not be
interpreted as a claim that this repository is the original first-place system.

## Reproduction Scope

What was reproduced/adapted:

- The competition-style inference direction from the original 1st-place
  solution
- Multi-model prediction generation
- Weighted Boxes Fusion over model predictions
- High-resolution Mask R-CNN mask generation after WBF
- Kaggle submission encoding
- Controlled inference/post-processing ablations

What was changed or added for this course project:

- Repository cleanup and modular helper organization under `src/`
- Report-friendly wrapper scripts under `scripts/`
- Local and Kaggle notebook packaging
- Offline wheel dataset workflow for Kaggle internet-off submission
- Documentation for reproduction, repository structure, and experiments

What was not fully reproduced:

- We did not necessarily retrain every original competition model from scratch.
- The final result relies on provided/local final checkpoints placed under
  `final_ckpth/`.
- Training experiments in `tools/` are exploratory additions and are not claimed
  to reproduce the entire original competition training pipeline.

## Team / Contributors

Team members:

- 周恭麟
- 陳冠瑄
- 馬停偉
- 楊詠翔


## References

- Kaggle competition: https://www.kaggle.com/competitions/hubmap-hacking-the-human-vasculature
- Original 1st-place repository: https://github.com/tascj/kaggle-hubmap-hacking-the-human-vasculature
- Original 1st-place write-up: https://www.kaggle.com/competitions/hubmap-hacking-the-human-vasculature/writeups/tascj-1st-place-solution
- RTMDet: https://arxiv.org/abs/2212.07784
- Mask R-CNN: https://arxiv.org/abs/1703.06870
- Cascade R-CNN: https://arxiv.org/abs/1712.00726
- YOLOX: https://arxiv.org/abs/2107.08430
- Weighted Boxes Fusion: https://arxiv.org/abs/1910.13302
- MMDetection paper: https://arxiv.org/abs/1906.07155
- MMDetection repository: https://github.com/open-mmlab/mmdetection
