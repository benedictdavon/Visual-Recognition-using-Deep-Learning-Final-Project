import argparse
import sys
from pathlib import Path

import torch
from mmengine.config import Config
from mmengine.runner import load_checkpoint
from mmdet.apis import init_detector
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import custom_modules  # noqa: E402,F401


def parse_args():
    parser = argparse.ArgumentParser(
        description="Dump one EMA model from a MultiEMADetector checkpoint.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ema-id", type=int, default=2)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    config = require_file(args.config, "--config")
    checkpoint = require_file(args.checkpoint, "--checkpoint")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    register_all_modules()
    cfg = Config.fromfile(config)
    model = MODELS.build(cfg.model)
    load_checkpoint(model, str(checkpoint), map_location="cpu")

    if not hasattr(model, "ema_models"):
        raise RuntimeError(
            "Loaded model has no `ema_models`. Is this a MultiEMADetector "
            "training checkpoint?")
    if args.ema_id < 0 or args.ema_id >= len(model.ema_models):
        raise IndexError(
            f"--ema-id {args.ema_id} is out of range for "
            f"{len(model.ema_models)} EMA models.")

    ema_model = model.ema_models[args.ema_id]
    state_dict = {
        key: value.detach().cpu()
        for key, value in ema_model.state_dict().items()
    }
    checkpoint_obj = dict(
        state_dict=state_dict,
        meta=dict(
            source_checkpoint=str(checkpoint),
            ema_id=args.ema_id,
            config=str(config),
        ),
    )
    torch.save(checkpoint_obj, output)
    print(f"Saved EMA {args.ema_id} checkpoint: {output}")

    verify_with_init_detector(config, output)
    print("Verified dumped checkpoint with init_detector.")


def verify_with_init_detector(config, checkpoint):
    try:
        init_detector(str(config), str(checkpoint), device="cpu")
    except Exception as exc:
        raise RuntimeError(
            "Dumped checkpoint was saved, but init_detector could not load it: "
            f"{exc}") from exc


def require_file(path, name):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{name} does not exist: {path}")
    return path


if __name__ == "__main__":
    main()
