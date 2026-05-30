import argparse
import copy
import os
import os.path as osp
import sys
from pathlib import Path

from mmengine.config import Config
from mmengine.runner import Runner, set_random_seed
from mmdet.utils import setup_cache_size_limit_of_dynamo


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a faithful m0.py Swin-S MultiEMA Mask R-CNN recipe.")
    parser.add_argument("--config", default="configs/m0.py")
    parser.add_argument("--fold", type=int, choices=[0, 1], default=0)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--image-size", type=int, default=1280)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--accumulative-counts",
        type=int,
        default=8,
        help="Gradient accumulation steps. batch_size=1 + 8 accumulation approximates official batch_size=8.")
    parser.add_argument(
        "--scale-schedule-for-accum",
        action="store_true",
        help=(
            "If max/val/save intervals are not overridden, multiply the "
            "official schedule by accumulative_counts so optimizer-update "
            "count matches the original batch_size=8 recipe. This is slower "
            "but most faithful."))
    parser.add_argument("--max-iters", type=int)
    parser.add_argument("--val-interval", type=int)
    parser.add_argument("--save-interval", type=int)
    parser.add_argument("--score-thr", type=float, default=0.001)
    parser.add_argument("--max-per-img", type=int, default=300)
    parser.add_argument(
        "--no-backbone-checkpointing",
        action="store_true",
        help="Disable Swin with_cp activation checkpointing. Uses more VRAM but is usually faster.")
    parser.add_argument(
        "--cudnn-benchmark",
        action="store_true",
        help="Enable cudnn_benchmark for fixed-size training crops.")
    parser.add_argument(
        "--pin-memory",
        action="store_true",
        help="Enable DataLoader pinned memory.")
    parser.add_argument("--dataset1-ratio", type=int, default=3)
    parser.add_argument("--dataset2-ratio", type=int, default=5)
    parser.add_argument("--no-dataset2", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument(
        "--quiet-logger",
        action="store_true",
        help="Set MMEngine logger interval very high so tqdm stays clean.")
    parser.add_argument("--no-val", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--tqdm-interval", type=float, default=1.0)
    parser.add_argument("--launcher", default="none")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help="Resume automatically, or pass a checkpoint path.")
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
    validate_data_root(data_root, args.fold, not args.no_dataset2)

    cfg = Config.fromfile(config_path)
    patch_config(cfg, args, data_root)
    patched_config = Path(cfg.work_dir) / "patched_config.py"

    if is_main_process():
        Path(cfg.work_dir).mkdir(parents=True, exist_ok=True)
        cfg.dump(str(patched_config))
        print_launch_summary(cfg, args, data_root, patched_config)

    runner = Runner.from_cfg(cfg)
    runner.train()


def patch_config(cfg, args, data_root):
    require_positive(args.image_size, "--image-size")
    require_positive(args.batch_size, "--batch-size")
    require_positive(args.accumulative_counts, "--accumulative-counts")
    require_positive(args.dataset1_ratio, "--dataset1-ratio")
    require_positive(args.dataset2_ratio, "--dataset2-ratio")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be >= 0.")

    cfg.work_dir = str(Path(args.work_dir))
    cfg.launcher = args.launcher
    cfg.data_root = path_with_trailing_slash(data_root)
    cfg.img_prefix = str(data_root / "train")
    cfg.fold = args.fold
    cfg.seed = args.seed
    cfg.image_size = args.image_size
    cfg.batch_size = args.batch_size
    cfg.accumulative_counts = args.accumulative_counts
    cfg.scale_schedule_for_accum = args.scale_schedule_for_accum
    cfg.score_thr = args.score_thr
    cfg.max_per_img = args.max_per_img
    cfg.use_dataset2 = not args.no_dataset2
    cfg.dataset1_ratio = args.dataset1_ratio
    cfg.dataset2_ratio = args.dataset2_ratio

    patch_model_test_cfg(cfg, args.score_thr, args.max_per_img)
    patch_runtime_speed_options(cfg, args)
    patch_image_size(cfg, args.image_size)
    patch_data(cfg, data_root, args)
    patch_train_schedule(cfg, args)
    patch_optimizer(cfg, args)
    patch_logging_and_progress(cfg, args)
    patch_resume(cfg, args.resume)

    cfg.randomness = dict(seed=args.seed, deterministic=False)
    set_random_seed(args.seed, deterministic=False)


def patch_model_test_cfg(cfg, score_thr, max_per_img):
    detector = cfg.model.detector
    detector.test_cfg.rcnn.score_thr = score_thr
    detector.test_cfg.rcnn.max_per_img = max_per_img


def patch_runtime_speed_options(cfg, args):
    detector = cfg.model.detector
    if args.no_backbone_checkpointing:
        detector.backbone.with_cp = False
    cfg.env_cfg.cudnn_benchmark = bool(args.cudnn_benchmark)


def patch_image_size(cfg, image_size):
    img_scale = (image_size, image_size)
    cfg.img_scale = img_scale

    # Preserve official m0.py train Resize(scale=(512, 512)); only the final
    # random crop canvas and validation/test resize are patched.
    for transform in cfg.train_pipeline:
        if transform.type == "RandomRotateScaleCrop":
            transform.img_scale = img_scale
    for transform in cfg.test_pipeline:
        if transform.type == "Resize":
            transform.scale = img_scale


def patch_data(cfg, data_root, args):
    data_root_str = path_with_trailing_slash(data_root)
    image_root = str(data_root / "train")
    train_ann = f"dtrain{args.fold}i.json"
    val_ann = f"dval{args.fold}i.json"

    patch_dataset(cfg.train_dataset1, data_root_str, train_ann, image_root,
                  cfg.train_pipeline)
    patch_dataset(cfg.train_dataset2, data_root_str,
                  "dtrain_dataset2_dropdup.json", image_root,
                  cfg.train_pipeline)

    cfg.train_dataloader.batch_size = args.batch_size
    cfg.train_dataloader.num_workers = args.num_workers
    cfg.train_dataloader.persistent_workers = args.num_workers > 0
    cfg.train_dataloader.pin_memory = bool(args.pin_memory)
    if args.no_dataset2:
        cfg.train_dataloader.sampler = dict(type="DefaultSampler", shuffle=True)
        cfg.train_dataloader.dataset = copy.deepcopy(cfg.train_dataset1)
    else:
        source_ratio = [args.dataset1_ratio, args.dataset2_ratio]
        cfg.train_dataloader.sampler = build_train_sampler(
            args.batch_size, source_ratio)
        cfg.train_dataloader.dataset = dict(
            type="ConcatDataset",
            datasets=[
                copy.deepcopy(cfg.train_dataset1),
                copy.deepcopy(cfg.train_dataset2)
            ])

    patch_dataset(cfg.val_dataloader.dataset, data_root_str, val_ann,
                  image_root, cfg.test_pipeline)
    cfg.val_dataloader.num_workers = args.num_workers
    cfg.val_dataloader.persistent_workers = args.num_workers > 0
    cfg.val_dataloader.pin_memory = bool(args.pin_memory)
    cfg.test_dataloader = copy.deepcopy(cfg.val_dataloader)

    patch_evaluator(cfg.val_evaluator, str(data_root / val_ann))
    cfg.test_evaluator = copy.deepcopy(cfg.val_evaluator)


def build_train_sampler(batch_size, source_ratio):
    ratio_sum = sum(source_ratio)
    if batch_size >= ratio_sum and batch_size % ratio_sum == 0:
        return dict(
            type="GroupMultiSourceSampler",
            batch_size=batch_size,
            source_ratio=source_ratio)
    return dict(
        type="SourceRatioConcatSampler",
        source_ratio=source_ratio,
        shuffle=True)


def patch_dataset(dataset_cfg, data_root, ann_file, image_root, pipeline):
    dataset_cfg.data_root = data_root
    dataset_cfg.ann_file = ann_file
    dataset_cfg.data_prefix = dict(img=image_root)
    dataset_cfg.pipeline = copy.deepcopy(pipeline)


def patch_evaluator(evaluator_cfg, ann_file):
    if isinstance(evaluator_cfg, (list, tuple)):
        for evaluator in evaluator_cfg:
            patch_evaluator(evaluator, ann_file)
        return
    evaluator_cfg.ann_file = ann_file


def patch_train_schedule(cfg, args):
    schedule_scale = args.accumulative_counts if args.scale_schedule_for_accum else 1
    if args.max_iters is not None:
        require_positive(args.max_iters, "--max-iters")
        cfg.train_cfg.max_iters = args.max_iters
    elif schedule_scale != 1:
        cfg.train_cfg.max_iters = int(cfg.train_cfg.max_iters) * schedule_scale

    if args.val_interval is not None:
        require_positive(args.val_interval, "--val-interval")
        cfg.train_cfg.val_interval = args.val_interval
    elif schedule_scale != 1:
        cfg.train_cfg.val_interval = int(cfg.train_cfg.val_interval) * schedule_scale

    if args.save_interval is not None:
        require_positive(args.save_interval, "--save-interval")
        cfg.default_hooks.checkpoint.interval = args.save_interval
    else:
        cfg.default_hooks.checkpoint.interval = cfg.train_cfg.val_interval

    if args.no_val:
        cfg.val_cfg = None
        cfg.val_dataloader = None
        cfg.val_evaluator = None


def patch_optimizer(cfg, args):
    if args.amp:
        cfg.optim_wrapper.type = "AmpOptimWrapper"
        cfg.optim_wrapper.loss_scale = "dynamic"
    else:
        cfg.optim_wrapper.type = "OptimWrapper"
        if "loss_scale" in cfg.optim_wrapper:
            del cfg.optim_wrapper["loss_scale"]

    cfg.optim_wrapper.accumulative_counts = args.accumulative_counts
    effective_batch = args.batch_size * args.accumulative_counts * world_size()
    official_base_batch = cfg.auto_scale_lr.get("base_batch_size", 16)
    base_lr = args.lr if args.lr is not None else 1e-4
    cfg.optim_wrapper.optimizer.lr = base_lr * effective_batch / official_base_batch
    cfg.auto_scale_lr.enable = False


def patch_logging_and_progress(cfg, args):
    require_positive(args.log_interval, "--log-interval")
    if args.quiet_logger:
        cfg.default_hooks.logger.interval = int(cfg.train_cfg.max_iters) + 1
    else:
        cfg.default_hooks.logger.interval = args.log_interval

    hooks = list(cfg.get("custom_hooks", []))
    hooks = [
        hook for hook in hooks
        if not (isinstance(hook, dict)
                and hook.get("type") == "TqdmProgressHook")
    ]
    if not args.no_progress:
        hooks.append(
            dict(
                type="TqdmProgressHook",
                mininterval=args.tqdm_interval,
                leave=True))
    cfg.custom_hooks = hooks


def patch_resume(cfg, resume_arg):
    if resume_arg is None:
        cfg.resume = False
        return
    cfg.resume = True
    if resume_arg != "auto":
        checkpoint = require_file(resume_arg, "--resume")
        cfg.load_from = str(checkpoint)


def validate_data_root(data_root, fold, use_dataset2):
    names = [f"dtrain{fold}i.json", f"dval{fold}i.json"]
    if use_dataset2:
        names.append("dtrain_dataset2_dropdup.json")
    for name in names:
        require_file(data_root / name, name)
    require_dir(data_root / "train", "train image directory")


def print_launch_summary(cfg, args, data_root, patched_config):
    train_ann = data_root / f"dtrain{args.fold}i.json"
    val_ann = data_root / f"dval{args.fold}i.json"
    sampler = cfg.train_dataloader.sampler
    detector = cfg.model.detector
    print("Experiment: Exp04 faithful m0 Swin-S MultiEMA recipe")
    print(f"Config: {args.config}")
    print(f"Backbone: {detector.backbone.type}")
    print(f"EMA momentums: {cfg.model.momentums}")
    print(f"Image size: {args.image_size}")
    print("Train resize before crop: 512x512 (official m0 recipe)")
    print(f"Batch size per GPU: {args.batch_size}")
    print(f"Accumulative counts: {args.accumulative_counts}")
    print(f"Schedule scaled for accumulation: {args.scale_schedule_for_accum}")
    print(f"Effective batch size: {args.batch_size * args.accumulative_counts * world_size()}")
    print(f"Optimizer wrapper: {cfg.optim_wrapper.type}")
    print(f"Learning rate: {cfg.optim_wrapper.optimizer.lr}")
    print(f"Backbone checkpointing with_cp: {detector.backbone.with_cp}")
    print(f"cudnn_benchmark: {cfg.env_cfg.cudnn_benchmark}")
    print(f"DataLoader pin_memory: {cfg.train_dataloader.get('pin_memory', False)}")
    print(f"Sampler: {get_cfg_value(sampler, 'type')}")
    source_ratio = get_cfg_value(sampler, "source_ratio")
    if source_ratio is not None:
        print(f"Source ratio dataset1:dataset2 = {source_ratio}")
    print(f"Fold: {args.fold}")
    print(f"Seed: {args.seed}")
    print(f"Data root: {data_root}")
    print(f"Train annotation: {train_ann}")
    print(f"Val annotation: {val_ann}")
    print(f"Score threshold: {args.score_thr}")
    print(f"Max per image: {args.max_per_img}")
    print(f"Validation enabled: {not args.no_val}")
    print(f"Max iters: {cfg.train_cfg.max_iters}")
    print(f"Val interval: {cfg.train_cfg.val_interval}")
    print(f"Save interval: {cfg.default_hooks.checkpoint.interval}")
    print(f"Work dir: {cfg.work_dir}")
    print(f"Patched config: {patched_config}")


def require_file(path, name):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{name} does not exist: {path}")
    return path


def get_cfg_value(cfg, key, default=None):
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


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


def world_size():
    return int(os.environ.get("WORLD_SIZE", "1"))


if __name__ == "__main__":
    main()
