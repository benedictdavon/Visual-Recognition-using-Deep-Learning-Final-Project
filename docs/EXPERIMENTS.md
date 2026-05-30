# Experiments

## Exp01: exp01_baseline_dilation_sweep

This experiment keeps the model fixed and sweeps only inference/postprocessing
choices, especially mask dilation. It is intended as the first controlled local
check before changing architecture, pseudo-labeling, TTA, or training recipes.

### Single-checkpoint / Existing Prediction PKL Mode

```bash
python tools/run_inference_sweep.py \
  --config configs/r0.py \
  --checkpoint work_dirs/r0/best_ema.pth \
  --test-dir ../data/test \
  --sample-submission ../data/sample_submission.csv \
  --prediction-pkl outputs/baseline_predictions.pkl \
  --output-dir outputs/exp01_dilation_sweep \
  --dilate-iters-list 0,1,2,4
```

If `--prediction-pkl` is omitted, the script will run local inference with
`--config` and `--checkpoint`, dump `baseline_predictions.pkl`, and then run the
same sweep.

### Multi-PKL WBF Mode

```bash
python tools/run_inference_sweep.py \
  --config configs/r0.py \
  --checkpoint work_dirs/r0/best_ema.pth \
  --test-dir ../data/test \
  --sample-submission ../data/sample_submission.csv \
  --prediction-pkls outputs/r0.pkl,outputs/r1.pkl,outputs/m0.pkl \
  --weights 2,2,1 \
  --wbf-iou-list 0.60,0.65,0.70 \
  --score-thr-list 0.001 \
  --dilate-iters-list 0,1,2,4 \
  --output-dir outputs/exp01_wbf_dilation_sweep
```

When WBF removes masks from the box predictions, the script uses `--config` and
`--checkpoint` to regenerate masks for the fused boxes.

### Optional Validation Evaluation

```bash
python tools/run_inference_sweep.py \
  --config configs/r0.py \
  --checkpoint work_dirs/r0/best_ema.pth \
  --test-dir ../data/train \
  --sample-submission outputs/val_sample_submission.csv \
  --prediction-pkl outputs/val_predictions.pkl \
  --output-dir outputs/exp01_val_dilation_sweep \
  --ann-file ../data/dval0i.json \
  --image-root ../data/train \
  --eval-val
```

If COCO evaluation cannot run, the script still writes submissions and summary
stats, then records the evaluation issue in `sweep_metrics.csv`.

For validation sweeps, `--sample-submission` must be a CSV whose `id` column
matches the validation images being predicted. The Kaggle test sample is only
appropriate for test-directory submissions.

### Generated Files

Each variant writes:

```text
submission_<variant_name>.csv
```

The first no-dilation variant is also copied to:

```text
submission.csv
```

The sweep always writes:

```text
sweep_summary.csv
sweep_summary.json
```

With `--eval-val`, it also writes:

```text
sweep_metrics.csv
```

### Choosing A Final Submission

Start by comparing `dilate0`, `dilate1`, `dilate2`, and `dilate4`. Keep the
no-dilation candidate even if dilation looks better on a public-style check.
Dilation may improve public score by closing small mask gaps, but it can also
hurt validation or private score by expanding vessels into nearby structures.

## Exp02: Train r0 fold1 EMA diversity model

Experiment name: `exp02_train_r0_fold1_ema`

This experiment keeps the `r0.py` RTMDet-x model recipe intact and changes only
the i-split fold, seed, and output directory. The goal is to produce another
EMA checkpoint that can later be added as a WBF member alongside the baseline
checkpoint.

### Single GPU

```bash
python tools/train_r0_fold.py \
  --fold 1 \
  --seed 3407 \
  --config configs/r0.py \
  --data-root ../data \
  --work-dir work_dirs/exp02_r0_fold1_seed3407 \
  --amp
```

Useful local overrides:

```bash
python tools/train_r0_fold.py \
  --fold 1 \
  --seed 3407 \
  --config configs/r0.py \
  --data-root ../data \
  --work-dir work_dirs/exp02_r0_fold1_seed3407 \
  --amp \
  --batch-size 4 \
  --save-interval 5000
```

To skip validation during training and only save checkpoints:

```bash
python tools/train_r0_fold.py \
  --fold 1 \
  --seed 3407 \
  --config configs/r0.py \
  --data-root ../data \
  --work-dir work_dirs/exp02_r0_fold1_seed3407 \
  --amp \
  --batch-size 4 \
  --num-workers 2 \
  --save-interval 5000 \
  --no-val
```

### DDP

```bash
torchrun --nproc_per_node=2 tools/train_r0_fold.py \
  --fold 1 \
  --seed 3407 \
  --config configs/r0.py \
  --data-root ../data \
  --work-dir work_dirs/exp02_r0_fold1_seed3407 \
  --amp \
  --launcher pytorch
```

### Expected Outputs

The launcher writes:

```text
work_dirs/exp02_r0_fold1_seed3407/patched_config.py
work_dirs/exp02_r0_fold1_seed3407/iter_XXXXX.pth
work_dirs/exp02_r0_fold1_seed3407/YYYYMMDD_HHMMSS/*.log
```

The patched config is the exact recipe used for training and should be kept
with the checkpoint.

### Parse Metrics

```bash
python tools/parse_ema_metrics.py \
  --log-file work_dirs/exp02_r0_fold1_seed3407/YOUR_LOG_FILE.log \
  --output-csv work_dirs/exp02_r0_fold1_seed3407/validation_history.csv \
  --output-json work_dirs/exp02_r0_fold1_seed3407/best_metric.json
```

The parser ranks `ema_model.0`, `ema_model.1`, `ema_model.2`, and `orig_model`
by segmentation metric first, then bbox metric. Do not compare only the latest
checkpoint; evaluate all EMA models because the best EMA id can differ by fold
and iteration.

### Dump The Selected EMA

```bash
python tools/dump_best_ema.py \
  --config work_dirs/exp02_r0_fold1_seed3407/patched_config.py \
  --checkpoint work_dirs/exp02_r0_fold1_seed3407/iter_XXXXX.pth \
  --ema-id 2 \
  --output work_dirs/exp02_r0_fold1_seed3407/best_ema.pth
```

Use the `ema_id` and iteration selected from `best_metric.json`; `ema-id 2` is
only the usual starting guess.

### Later WBF Use

After dumping `best_ema.pth`, run inference for both the baseline checkpoint and
the fold1 EMA checkpoint, then include both prediction PKLs in the WBF sweep:

```bash
python tools/run_inference_sweep.py \
  --config configs/r0.py \
  --checkpoint work_dirs/exp02_r0_fold1_seed3407/best_ema.pth \
  --test-dir ../data/test \
  --sample-submission ../data/sample_submission.csv \
  --prediction-pkls outputs/baseline_r0.pkl,outputs/exp02_r0_fold1.pkl \
  --weights 2,2 \
  --wbf-iou-list 0.60,0.65,0.70 \
  --score-thr-list 0.001 \
  --dilate-iters-list 0,1,2,4 \
  --output-dir outputs/exp02_wbf_with_baseline
```

## Exp03: Configurable Mask R-CNN / Cascade Mask R-CNN training

Experiment name: `exp03_maskrcnn_configurable`

This experiment trains a mask-oriented Mask R-CNN family model for controlled
diversity. It is intended to be used after training either as a high-resolution
mask generator for the current best WBF boxes, or as a low weight additional
WBF box member. It does not change the RTMDet architecture, does not use
external data, and defaults to no pretrained weights.

The current best inference setup should remain the reference:

```text
10-model WBF, IoU 0.70, score_thr 0.001, max_per_img 300,
m1i Mask R-CNN mask generator, dilation 0
```

Do not add dilation for this experiment unless a separate validation sweep
proves it helps; the current no-dilation setup is stronger.

### Pretrained Swin-S Retrain

This is the recommended improvement after the no-pretrain R50 baseline. It
starts a fresh HuBMAP training run from the official COCO-pretrained Swin-S
Mask R-CNN checkpoint used by the original `m0/m1` family:

```bash
python tools/train_maskrcnn_experiment.py \
  --model-type mask_rcnn \
  --backbone-type swin_s \
  --pretrained strongest \
  --image-size 1280 \
  --fold 0 \
  --seed 3407 \
  --data-root data \
  --work-dir work_dirs/exp03_swin_s_1280_fold0_seed3407_pretrained \
  --batch-size 1 \
  --num-workers 2 \
  --max-iters 40000 \
  --val-interval 5000 \
  --save-interval 5000 \
  --amp
```

Use `--no-val` if validation is too disruptive during training, then validate
all saved checkpoints afterward. This run is a clean retrain from iteration 0;
do not pass `--resume` unless intentionally continuing a previous run.

### Default Lightweight Run

Recommended first run for an 8GB GPU:

```bash
python tools/train_maskrcnn_experiment.py \
  --model-type mask_rcnn \
  --backbone-type resnet \
  --backbone-depth 50 \
  --image-size 1024 \
  --fold 0 \
  --seed 3407 \
  --data-root ../data \
  --work-dir work_dirs/exp03_maskrcnn_r50_1024_fold0_seed3407 \
  --batch-size 1 \
  --num-workers 2 \
  --amp
```

If the prepared data lives inside the repo, use `--data-root data` instead of
`--data-root ../data`.

### Stronger Optional Run

Try this only if memory allows:

```bash
python tools/train_maskrcnn_experiment.py \
  --model-type cascade_mask_rcnn \
  --backbone-type resnet \
  --backbone-depth 101 \
  --image-size 1440 \
  --fold 0 \
  --seed 3407 \
  --data-root ../data \
  --work-dir work_dirs/exp03_cascade_r101_1440_fold0_seed3407 \
  --batch-size 1 \
  --num-workers 2 \
  --amp
```

If 1440 is unstable on a T4 or 8GB laptop GPU, fall back to
`--image-size 1024` before changing anything else.

### DDP Example

```bash
torchrun --nproc_per_node=2 tools/train_maskrcnn_experiment.py \
  --model-type mask_rcnn \
  --backbone-type resnet \
  --backbone-depth 50 \
  --image-size 1024 \
  --fold 0 \
  --seed 3407 \
  --data-root ../data \
  --work-dir work_dirs/exp03_maskrcnn_r50_1024_fold0_seed3407 \
  --batch-size 1 \
  --num-workers 2 \
  --amp \
  --launcher pytorch
```

### Dataset2 Control

By default the launcher uses both the selected i-split fold and
`dtrain_dataset2_dropdup.json` with source ratio `3:5`, matching the style of
the official repo. To disable dataset2:

```bash
python tools/train_maskrcnn_experiment.py \
  --model-type mask_rcnn \
  --backbone-type resnet \
  --backbone-depth 50 \
  --image-size 1024 \
  --fold 0 \
  --seed 3407 \
  --data-root ../data \
  --work-dir work_dirs/exp03_maskrcnn_r50_1024_fold0_no_dataset2 \
  --batch-size 1 \
  --num-workers 2 \
  --amp \
  --no-dataset2
```

### Expected Outputs

The launcher writes:

```text
work_dirs/exp03_*/patched_config.py
work_dirs/exp03_*/iter_XXXXX.pth
work_dirs/exp03_*/YYYYMMDD_HHMMSS/*.log
```

The patched config is the exact training recipe and should stay paired with
the checkpoint.

### Parse Metrics

```bash
python tools/parse_maskrcnn_metrics.py \
  --log-file work_dirs/exp03_maskrcnn_r50_1024_fold0_seed3407/YOUR_LOG_FILE.log \
  --output-csv work_dirs/exp03_maskrcnn_r50_1024_fold0_seed3407/validation_history.csv \
  --output-json work_dirs/exp03_maskrcnn_r50_1024_fold0_seed3407/best_metric.json
```

The parser ranks primarily by segmentation metric, preferring
`segm/blood_vessel_mAP@60` or `segm_mAP` when present, then by bbox metric.
Choose the checkpoint iteration from validation rather than automatically using
the latest checkpoint.

### Export Checkpoint

```bash
python tools/export_maskrcnn_checkpoint.py \
  --config work_dirs/exp03_maskrcnn_r50_1024_fold0_seed3407/patched_config.py \
  --checkpoint work_dirs/exp03_maskrcnn_r50_1024_fold0_seed3407/iter_XXXXX.pth \
  --output work_dirs/exp03_maskrcnn_r50_1024_fold0_seed3407/best_maskrcnn.pth
```

The export helper verifies that `init_detector` can load the config/checkpoint
pair, then copies the checkpoint to the selected inference-ready path.

### Use As Mask Generator

This is the preferred first integration test. Keep the current best WBF boxes
fixed and replace only the mask generator config/checkpoint:

```text
WBF IoU: 0.70
score_thr: 0.001
max_per_img: 300
dilation: 0
mask config: work_dirs/exp03_*/patched_config.py
mask checkpoint: work_dirs/exp03_*/best_maskrcnn.pth
```

This isolates whether the new Mask R-CNN improves mask quality without changing
the strong 10-model box ensemble.

### Use As Extra WBF Member

After the mask-generator test, run inference with the Mask R-CNN checkpoint and
add its prediction PKL as a low-weight WBF member:

```bash
python tools/run_inference_sweep.py \
  --config work_dirs/exp03_maskrcnn_r50_1024_fold0_seed3407/patched_config.py \
  --checkpoint work_dirs/exp03_maskrcnn_r50_1024_fold0_seed3407/best_maskrcnn.pth \
  --test-dir ../data/test \
  --sample-submission ../data/sample_submission.csv \
  --prediction-pkls outputs/best10.pkl,outputs/exp03_maskrcnn.pkl \
  --weights 10,1 \
  --wbf-iou-list 0.70 \
  --score-thr-list 0.001 \
  --max-per-img-list 300 \
  --dilate-iters-list 0 \
  --output-dir outputs/exp03_best10_plus_maskrcnn
```

Start with weight `1`. Increase only if validation or a careful LB probe shows
that the Mask R-CNN boxes are complementary rather than noisy.

## Exp04: Faithful m0 Swin-S MultiEMA Recipe

Experiment name: `exp04_m0_recipe_swin_s_ema`

Exp03 showed that a generic pretrained Swin-S Mask R-CNN improves over the
R50 baseline but still trails the official `m1i` mask generator. Exp04 closes
the recipe gap by training from `configs/m0.py` directly:

```text
Swin-S Mask R-CNN
COCO-pretrained full detector init
MultiEMADetector + MultiEMAHook
official m0 augmentations
dataset1:dataset2 ratio 3:5
FastCocoMetric bbox+segm validation
```

For 8GB GPUs, the launcher uses `batch_size=1` plus gradient accumulation and
`SourceRatioConcatSampler`, which expresses the `3:5` source ratio across
consecutive iterations instead of inside a single batch.

### Fast Local Probe

This is the practical first run on an 8GB GPU. It restores EMA, the official
augmentations, and source-ratio sampling, but does not multiply the schedule by
the accumulation count:

```bash
python tools/train_m0_recipe_ema.py \
  --fold 0 \
  --seed 3407 \
  --data-root data \
  --work-dir work_dirs/exp04_m0_recipe_swin_s_ema_fold0_seed3407 \
  --image-size 1280 \
  --batch-size 1 \
  --accumulative-counts 1 \
  --num-workers 2 \
  --amp
```

This keeps the official schedule from `configs/m0.py` unless you override it.
The default validation threshold is patched to `score_thr=0.001` and
`max_per_img=300`, matching the local `m1i` comparison setup.

### Faithful Long Run

This run preserves the effective batch size and optimizer-update count of the
original batch-size-8 recipe. It is much slower, but it is the cleanest attempt
to reproduce and beat the `m1i` family locally:

```bash
python tools/train_m0_recipe_ema.py \
  --fold 0 \
  --seed 3407 \
  --data-root data \
  --work-dir work_dirs/exp04_m0_recipe_swin_s_ema_fold0_seed3407_long \
  --image-size 1280 \
  --batch-size 1 \
  --accumulative-counts 8 \
  --scale-schedule-for-accum \
  --num-workers 2 \
  --amp
```

With the default `m0.py` schedule this expands `22400` mini-batch iterations to
`179200` mini-batch iterations so the number of optimizer updates remains
comparable to the official recipe.

If validation slows training too much:

```bash
python tools/train_m0_recipe_ema.py \
  --fold 0 \
  --seed 3407 \
  --data-root data \
  --work-dir work_dirs/exp04_m0_recipe_swin_s_ema_fold0_seed3407 \
  --image-size 1280 \
  --batch-size 1 \
  --accumulative-counts 8 \
  --scale-schedule-for-accum \
  --num-workers 2 \
  --amp \
  --no-val \
  --save-interval 8064
```

Then validate saved checkpoints manually with `test.py`.

### Parse EMA Metrics

Use the generated training log:

```bash
python tools/parse_ema_metrics.py \
  --log-file work_dirs/exp04_m0_recipe_swin_s_ema_fold0_seed3407/YOUR_LOG_DIR/YOUR_LOG.log \
  --output-csv work_dirs/exp04_m0_recipe_swin_s_ema_fold0_seed3407/validation_history.csv \
  --output-json work_dirs/exp04_m0_recipe_swin_s_ema_fold0_seed3407/best_metric.json
```

The checkpoint to beat is:

```text
m1i vessel segm mAP: 0.449
```

Evaluate all EMA models. Do not compare only the raw `orig_model` or the
latest checkpoint.

### Dump Best EMA

After selecting the best checkpoint/EMA id from `best_metric.json`:

```bash
python tools/dump_best_ema.py \
  --config work_dirs/exp04_m0_recipe_swin_s_ema_fold0_seed3407/patched_config.py \
  --checkpoint work_dirs/exp04_m0_recipe_swin_s_ema_fold0_seed3407/iter_XXXXX.pth \
  --ema-id 2 \
  --output work_dirs/exp04_m0_recipe_swin_s_ema_fold0_seed3407/best_ema.pth
```

### Integration

First try Exp04 as a mask generator only if its validation mask AP beats or
closely matches `m1i`. Otherwise, add it as a low-weight WBF member:

```bash
python tools/run_inference_sweep.py \
  --config work_dirs/exp04_m0_recipe_swin_s_ema_fold0_seed3407/patched_config.py \
  --checkpoint work_dirs/exp04_m0_recipe_swin_s_ema_fold0_seed3407/best_ema.pth \
  --test-dir data/test \
  --sample-submission data/sample_submission.csv \
  --prediction-pkls outputs/best10.pkl,outputs/exp04_m0_recipe.pkl \
  --weights 10,1 \
  --wbf-iou-list 0.70 \
  --score-thr-list 0.001 \
  --max-per-img-list 300 \
  --dilate-iters-list 0 \
  --output-dir outputs/exp04_best10_plus_m0_recipe
```
