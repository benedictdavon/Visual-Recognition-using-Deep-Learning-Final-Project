# HuBMAP Final Project

This project is based on the official 1st-place HuBMAP - Hacking the Human
Vasculature solution codebase.

- Competition: https://www.kaggle.com/competitions/hubmap-hacking-the-human-vasculature
- Original solution write-up: https://www.kaggle.com/competitions/hubmap-hacking-the-human-vasculature/discussion/429060

The current working pipeline is a multi-model inference ensemble with Weighted
Boxes Fusion and high-resolution Mask R-CNN mask generation. The original
training/inference entrypoints are preserved for reproducibility, while reusable
helpers are gradually organized under `src/`.

## Documentation

- [Repository structure](docs/repo_structure.md)
- [Reproduction steps](docs/reproduction_steps.md)
- [Method overview](docs/method_overview.md)
- [Experiment notes](docs/EXPERIMENTS.md)
- [Refactor plan](docs/refactor_plan.md)

## Environment Setup

Build the Docker image:

```
bash .dev_scripts/build.sh
```

Set environment variables:

```
export CODE_DIR="$PWD"
export DATA_DIR="$PWD/data"
```

Start a Docker container:

```
bash .dev_scripts/start.sh all
```

Inside the container:

```
cd /workspace
```

## Prepare Data

```
python tools/prepare_data.py
python tools/drop_duplicates.py
```

Follow [mmdet tutorial](https://mmdetection.readthedocs.io/en/latest/user_guides/dataset_prepare.html) to prepare coco dataset.

Directory structure should be as follows.

```
├── data
│   ├── coco
│   ├── dtrain0i.json
│   ├── dtrain1i.json
│   ├── dtrain_dataset2.json
│   ├── dtrain_dataset2_dropdup.json
│   ├── dtrainval.json
│   ├── dval0i.json
│   ├── dval1i.json
│   ├── polygons.jsonl
│   ├── sample_submission.csv
│   ├── test
│   ├── tile_meta.csv
│   ├── train
│   └── wsi_meta.csv
└── kaggle-hubmap-hacking-the-human-vasculature
    ├── LICENSE
    ├── README.md
    ├── configs
    ├── custom_modules
    ├── docker
    ├── test.py
    ├── tools
    ├── train.py
    └── work_dirs
```

## Training

### RTMDet-x (best single model)

```
python train.py configs/r0.py --amp
```

Equivalent wrapper:

```
python scripts/train.py configs/r0.py --amp
```

### Other models

```
python train.py configs/y0.py --amp

python train.py configs/m0.py --amp

python train.py configs/coco/sb.py --amp
python train.py configs/sb0.py --amp

python train.py configs/coco/s.py --amp
python train.py configs/s0.py --amp
```

## Inference And Submission

The main local/Kaggle inference utility is:

```
python tools/run_inference_sweep.py --help
```

Equivalent wrappers:

```
python scripts/infer.py --help
python scripts/ensemble.py --help
python scripts/make_submission.py --help
```

Best confirmed final setting:

- 10-model WBF using `r0i`, `r1i`, `s0i`, `s1i`, `sb0i`, `sb1i`, `y0i`,
  `y1i`, `m0i`, and `m1i`
- WBF IoU `0.70`
- score threshold `0.001`
- `max_per_img=300`
- no dilation
- `m1i` Mask R-CNN mask generator

See [reproduction steps](docs/reproduction_steps.md) for full commands.

## Original Inference Note

Check training log for best iteration and use `tools/dump_ckpt.py` to extract the best checkpoint.

Inference and ensemble could be found [here](https://www.kaggle.com/code/tascj0/hubmap-2023-release?scriptVersionId=139357383).
