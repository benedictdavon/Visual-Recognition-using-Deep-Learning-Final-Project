# Refactor Plan

This repository started as a competition solution repo, so the safest refactor
is incremental. The goal is to improve organization without changing model
behavior, postprocessing, WBF, mask generation, submission formatting, or
evaluation semantics.

## Behavior Boundaries

Do not change these unless explicitly requested:

- Model architecture configs and hyperparameters in `configs/` and
  `final_configs/`.
- Checkpoint paths and checkpoint contents.
- Dataset annotation names and expected local data layout.
- WBF settings and implementation semantics.
- Mask generation and mask encoding semantics.
- Kaggle submission columns and `prediction_string` format.
- Validation/evaluation metric logic.

## Current Entry Points

- Training: `train.py`, `tools/train_r0_fold.py`,
  `tools/train_maskrcnn_experiment.py`, `tools/train_m0_recipe_ema.py`.
- Testing/evaluation: `test.py`, `tools/parse_ema_metrics.py`,
  `tools/parse_maskrcnn_metrics.py`.
- Inference/submission: `tools/run_inference_sweep.py`,
  `notebooks/hubmap_submission_sweep.ipynb`,
  `kaggle_kernel/hubmap_submission_sweep.ipynb`.
- Checkpoint export: `tools/dump_ckpt.py`, `tools/dump_best_ema.py`,
  `tools/export_maskrcnn_checkpoint.py`.
- Custom MMDetection components: `custom_modules/`.

## Refactor Milestones

1. Add repository guardrails and `src/` scaffolding.
2. Extract pure submission helpers into `src/submission/`.
3. Extract WBF helpers into `src/ensemble/`.
4. Extract path/list parsing helpers into `src/utils/`.
5. Keep `tools/run_inference_sweep.py` as the backward-compatible CLI.
6. Add report-friendly wrapper scripts under `scripts/` only after module
   boundaries are stable.
7. Document the final layout and reproduction commands.
8. Run compile and CLI help checks after each meaningful step.

## Git Safety

Large generated folders are ignored before any commits:

- `data/`
- `final_ckpth/`
- `work_dirs/`
- `outputs/` contents
- Kaggle upload bundles
- offline wheel bundles

Commits should stage explicit files only.
