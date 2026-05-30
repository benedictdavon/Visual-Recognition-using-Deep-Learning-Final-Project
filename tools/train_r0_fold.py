import argparse
import os
import os.path as osp
import sys
from pathlib import Path

from mmengine.config import Config
from mmengine.logging import print_log
from mmengine.runner import Runner, set_random_seed
from mmdet.utils import setup_cache_size_limit_of_dynamo


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train r0 RTMDet-x on a controlled HuBMAP i-split fold.")
    parser.add_argument("--fold", type=int, choices=[0, 1], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="configs/r0.py")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--data-root", default="../data")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--launcher", default="none")
    parser.add_argument(
        "--no-val",
        action="store_true",
        help="Disable validation during training. Checkpoints are still saved.")
    parser.add_argument("--max-iters", type=int)
    parser.add_argument("--val-interval", type=int)
    parser.add_argument("--save-interval", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--local_rank", "--local-rank", type=int, default=0)
    args = parser.parse_args()
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)
    return args


def main():
    args = parse_args()
    setup_cache_size_limit_of_dynamo()

    config_path = require_file(args.config, "--config")
    data_root = require_dir(args.data_root, "--data-root").resolve()
    expected_files = validate_data_root(data_root)

    cfg = Config.fromfile(config_path)
    cfg.launcher = args.launcher
    cfg.work_dir = str(Path(args.work_dir))
    Path(cfg.work_dir).mkdir(parents=True, exist_ok=True)

    train_ann = f"dtrain{args.fold}i.json"
    val_ann = f"dval{args.fold}i.json"
    patch_fold_data(cfg, data_root, train_ann, val_ann)
    patch_runtime_options(cfg, args)
    if args.no_val:
        disable_validation(cfg)

    if args.amp:
        enable_amp(cfg)

    cfg.randomness = dict(seed=args.seed, deterministic=False)
    set_random_seed(args.seed, deterministic=False)

    patched_config = Path(cfg.work_dir) / "patched_config.py"
    if is_main_process():
        cfg.dump(str(patched_config))
        momentums = cfg.model.get("momentums", None)
        print("Experiment: exp02_train_r0_fold1_ema")
        print(f"Fold: {args.fold}")
        print(f"Seed: {args.seed}")
        print(f"Data root: {data_root}")
        print(f"Train annotation: {data_root / train_ann}")
        print(f"Val annotation: {data_root / val_ann}")
        print(f"Dataset2 annotation: {expected_files['dtrain_dataset2_dropdup.json']}")
        print(f"Validation enabled: {not args.no_val}")
        print(f"EMA momentums: {momentums}")
        print(f"Work dir: {cfg.work_dir}")
        print(f"Patched config: {patched_config}")

    runner = Runner.from_cfg(cfg)
    runner.train()


def patch_fold_data(cfg, data_root, train_ann, val_ann):
    data_root_str = path_with_trailing_slash(data_root)
    image_root = str(data_root / "train")

    cfg.data_root = data_root_str
    cfg.img_prefix = image_root

    patch_dataset(cfg.train_dataset1, data_root_str, train_ann, image_root)
    patch_dataset(cfg.train_dataset2, data_root_str,
                  "dtrain_dataset2_dropdup.json", image_root)
    patch_dataset(cfg.train_dataloader.dataset.datasets[0], data_root_str,
                  train_ann, image_root)
    patch_dataset(cfg.train_dataloader.dataset.datasets[1], data_root_str,
                  "dtrain_dataset2_dropdup.json", image_root)

    patch_dataset(cfg.val_dataloader.dataset, data_root_str, val_ann, image_root)
    patch_dataset(cfg.test_dataloader.dataset, data_root_str, val_ann, image_root)

    patch_evaluator(cfg.val_evaluator, str(data_root / val_ann))
    patch_evaluator(cfg.test_evaluator, str(data_root / val_ann))


def patch_runtime_options(cfg, args):
    if args.max_iters is not None:
        require_positive(args.max_iters, "--max-iters")
        cfg.train_cfg.max_iters = args.max_iters
    if args.val_interval is not None:
        require_positive(args.val_interval, "--val-interval")
        cfg.train_cfg.val_interval = args.val_interval
    if args.save_interval is not None:
        require_positive(args.save_interval, "--save-interval")
        cfg.default_hooks.checkpoint.interval = args.save_interval
    elif args.val_interval is not None:
        cfg.default_hooks.checkpoint.interval = args.val_interval

    if args.batch_size is not None:
        require_positive(args.batch_size, "--batch-size")
        cfg.train_dataloader.batch_size = args.batch_size
        if "sampler" in cfg.train_dataloader:
            cfg.train_dataloader.sampler.batch_size = args.batch_size
    if args.num_workers is not None:
        if args.num_workers < 0:
            raise ValueError("--num-workers must be >= 0.")
        cfg.train_dataloader.num_workers = args.num_workers
        cfg.val_dataloader.num_workers = args.num_workers
        cfg.test_dataloader.num_workers = args.num_workers
        if args.num_workers == 0:
            cfg.train_dataloader.persistent_workers = False
            cfg.val_dataloader.persistent_workers = False
            cfg.test_dataloader.persistent_workers = False


def enable_amp(cfg):
    optim_wrapper_type = cfg.optim_wrapper.type
    if optim_wrapper_type == "AmpOptimWrapper":
        print_log("AMP training is already enabled in config.",
                  logger="current",
                  level="WARNING")
        return
    if optim_wrapper_type != "OptimWrapper":
        raise TypeError(
            "--amp requires cfg.optim_wrapper.type='OptimWrapper', got "
            f"{optim_wrapper_type!r}.")
    cfg.optim_wrapper.type = "AmpOptimWrapper"
    cfg.optim_wrapper.loss_scale = "dynamic"


def disable_validation(cfg):
    cfg.val_cfg = None
    cfg.val_dataloader = None
    cfg.val_evaluator = None


def patch_dataset(dataset_cfg, data_root, ann_file, image_root):
    dataset_cfg.data_root = data_root
    dataset_cfg.ann_file = ann_file
    dataset_cfg.data_prefix = dict(img=image_root)


def patch_evaluator(evaluator_cfg, ann_file):
    if isinstance(evaluator_cfg, (list, tuple)):
        for evaluator in evaluator_cfg:
            patch_evaluator(evaluator, ann_file)
        return
    evaluator_cfg.ann_file = ann_file


def validate_data_root(data_root):
    expected_names = [
        "dtrain0i.json",
        "dval0i.json",
        "dtrain1i.json",
        "dval1i.json",
        "dtrain_dataset2_dropdup.json",
    ]
    paths = {}
    for name in expected_names:
        paths[name] = require_file(data_root / name, name)
    require_dir(data_root / "train", "train image directory")
    return paths


def require_file(path, name):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{name} does not exist: {path}")
    return path


def require_dir(path, name):
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"{name} does not exist: {path}")
    return path


def require_positive(value, name):
    if value <= 0:
        raise ValueError(f"{name} must be positive.")


def path_with_trailing_slash(path):
    path = str(Path(path))
    return path if path.endswith(osp.sep) else path + osp.sep


def is_main_process():
    return int(os.environ.get("RANK", "0")) == 0


if __name__ == "__main__":
    main()
