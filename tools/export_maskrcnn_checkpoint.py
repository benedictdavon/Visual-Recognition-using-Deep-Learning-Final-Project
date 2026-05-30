import argparse
import shutil
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Verify and export a Mask/Cascade Mask R-CNN checkpoint.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device used only for load verification. Default: cpu.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = require_file(args.config, "--config")
    checkpoint = require_file(args.checkpoint, "--checkpoint")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    verify_init_detector(config, checkpoint, args.device)
    if checkpoint.resolve() != output.resolve():
        shutil.copy2(checkpoint, output)

    print("Checkpoint export complete.")
    print(f"Config: {config}")
    print(f"Source checkpoint: {checkpoint}")
    print(f"Output checkpoint: {output}")


def verify_init_detector(config, checkpoint, device):
    try:
        import custom_modules  # noqa: F401
        from mmdet.apis import init_detector
    except Exception as exc:
        raise RuntimeError(
            "Failed to import MMDetection/custom modules. Run this inside the "
            "project Docker/MMDetection environment.") from exc

    try:
        model = init_detector(str(config), str(checkpoint), device=device)
    except Exception as exc:
        raise RuntimeError(
            "init_detector could not load this config/checkpoint pair. "
            f"Config={config}, checkpoint={checkpoint}") from exc

    model_type = type(model).__name__
    dataset_meta = getattr(model, "dataset_meta", None)
    classes = None
    if isinstance(dataset_meta, dict):
        classes = dataset_meta.get("classes")
    print(f"Verified init_detector on {device}: {model_type}")
    if classes is not None:
        print(f"Dataset classes: {classes}")


def require_file(path, name):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{name} does not exist: {path}")
    return path


if __name__ == "__main__":
    main()
