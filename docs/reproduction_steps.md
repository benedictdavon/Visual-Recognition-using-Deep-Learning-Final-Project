# Reproduction Steps

These steps preserve the current local/Docker workflow.

## 1. Build And Start Docker

```bash
bash .dev_scripts/build.sh
export CODE_DIR="$PWD"
export DATA_DIR="$PWD/data"
bash .dev_scripts/start.sh 0
```

Inside the container, work from:

```bash
cd /workspace
```

## 2. Prepare Data

```bash
python tools/prepare_data.py
python tools/drop_duplicates.py
```

Expected local files include:

```text
data/train/
data/test/
data/polygons.jsonl
data/sample_submission.csv
data/dtrain0i.json
data/dval0i.json
data/dtrain1i.json
data/dval1i.json
data/dtrain_dataset2_dropdup.json
```

## 3. Train Original RTMDet Baseline

```bash
python train.py configs/r0.py --amp
```

The wrapper is equivalent:

```bash
python scripts/train.py configs/r0.py --amp
```

## 4. Train Controlled Experiments

Fold/EMA diversity:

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

Mask-oriented experiment:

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

## 5. Run Final Inference / WBF / Submission

Best confirmed local/Kaggle setting:

- 10-model WBF
- WBF IoU `0.70`
- score threshold `0.001`
- `max_per_img=300`
- no dilation
- `m1i` Mask R-CNN mask generator

Single command pattern:

```bash
python tools/run_inference_sweep.py \
  --config final_configs/m0i.py \
  --checkpoint final_ckpth/m1i.pth \
  --test-dir data/test \
  --sample-submission data/sample_submission.csv \
  --prediction-pkls outputs/r0i/baseline_predictions.pkl,outputs/r1i/baseline_predictions.pkl,outputs/s0i/baseline_predictions.pkl,outputs/s1i/baseline_predictions.pkl,outputs/sb0i/baseline_predictions.pkl,outputs/sb1i/baseline_predictions.pkl,outputs/y0i/baseline_predictions.pkl,outputs/y1i/baseline_predictions.pkl,outputs/m0i/baseline_predictions.pkl,outputs/m1i/baseline_predictions.pkl \
  --weights 2,2,2,2,1,1,1,1,1,1 \
  --wbf-iou-list 0.70 \
  --score-thr-list 0.001 \
  --max-per-img-list 300 \
  --dilate-iters-list 0 \
  --mask-input-size 1440 \
  --output-dir outputs/final_wbf_sweep
```

The final file is:

```text
outputs/final_wbf_sweep/submission.csv
```

The wrapper is equivalent:

```bash
python scripts/ensemble.py [same arguments as tools/run_inference_sweep.py]
```

## 6. Validate Output Format

`tools/run_inference_sweep.py` validates that generated CSV columns are exactly:

```text
id,height,width,prediction_string
```

It also verifies output IDs match `sample_submission.csv`.
