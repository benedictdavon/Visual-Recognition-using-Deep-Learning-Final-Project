# Repository Structure

The repository keeps the original 1st-place solution entrypoints intact while
adding a cleaner modular layer under `src/`.

## Top-Level Layout

- `train.py`: original MMDetection training entrypoint.
- `test.py`: original MMDetection evaluation/test entrypoint.
- `tools/`: experiment, inference, checkpoint, metric, and data utilities.
- `custom_modules/`: registered MMDetection components used by configs.
- `configs/`: original training configs and experiment config templates.
- `final_configs/`: final inference configs paired with pretrained checkpoints.
- `scripts/`: stable wrapper commands for reports and demos.
- `src/`: reusable helper modules extracted from scripts.
- `notebooks/`: local notebook entrypoints.
- `kaggle_kernel/`: Kaggle notebook and kernel metadata.
- `docs/`: experiment notes, structure notes, and reproduction steps.
- `data/`: local competition data, ignored by git.
- `final_ckpth/`: local pretrained checkpoints, ignored by git.
- `outputs/`: generated submissions/predictions, ignored by git except
  placeholders.
- `work_dirs/`: training/evaluation outputs, ignored by git.

## Modular Code

- `src/inference/predictions.py`: prediction PKL loading, normalization, mask
  decoding, and result metadata helpers.
- `src/ensemble/wbf.py`: Weighted Boxes Fusion helper used by inference sweeps.
- `src/submission/formatter.py`: Kaggle CSV formatting, mask encoding,
  dilation, validation, and summary statistics.
- `src/submission/variants.py`: deterministic variant naming for sweeps.
- `src/utils/cli.py`: comma-separated list and weight parsing helpers.
- `src/utils/paths.py`: path validation helpers.

## Compatibility Policy

The old command paths remain valid. For example:

```bash
python train.py configs/r0.py --amp
python tools/run_inference_sweep.py --help
```

The report-friendly wrappers call the same logic:

```bash
python scripts/train.py configs/r0.py --amp
python scripts/infer.py --help
```

When in doubt, prefer preserving the original command path and adding a wrapper
instead of moving a behavior-sensitive file.
