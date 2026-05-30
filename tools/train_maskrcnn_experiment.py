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

SWIN_S_COCO_CHECKPOINT = (
    "https://download.openmmlab.com/mmdetection/v2.0/swin/"
    "mask_rcnn_swin-s-p4-w7_fpn_fp16_ms-crop-3x_coco/"
    "mask_rcnn_swin-s-p4-w7_fpn_fp16_ms-crop-3x_coco_"
    "20210903_104808-b92c91f1.pth")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a configurable HuBMAP Mask/Cascade Mask R-CNN.")
    parser.add_argument(
        "--config", default="configs/exp_maskrcnn_configurable.py")
    parser.add_argument(
        "--model-type",
        choices=["mask_rcnn", "cascade_mask_rcnn"],
        default="mask_rcnn")
    parser.add_argument(
        "--backbone-type",
        choices=["resnet", "swin_s"],
        default="resnet",
        help="Backbone family. swin_s matches the official m0/m1 Mask R-CNN family.")
    parser.add_argument(
        "--backbone-depth", type=int, choices=[50, 101], default=50)
    parser.add_argument(
        "--pretrained",
        choices=["none", "imagenet", "strongest"],
        default="none",
        help=(
            "Pretraining preset. 'strongest' uses the official COCO "
            "Swin-S Mask R-CNN checkpoint and requires --backbone-type swin_s. "
            "'imagenet' is available for ResNet backbones."))
    parser.add_argument(
        "--pretrained-checkpoint",
        help=(
            "Optional checkpoint/URL override. For strongest this is loaded "
            "as a full-model init_cfg; for imagenet it is loaded into the backbone."))
    parser.add_argument("--image-size", type=int, default=1024)
    parser.add_argument("--fold", type=int, choices=[0, 1], default=0)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-iters", type=int)
    parser.add_argument("--val-interval", type=int)
    parser.add_argument("--save-interval", type=int)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument(
        "--quiet-logger",
        action="store_true",
        help="Set the MMEngine logger interval very high so tqdm stays clean.")
    parser.add_argument("--amp", action="store_true", default=None)
    parser.add_argument("--launcher", default="none")
    parser.add_argument(
        "--no-val",
        action="store_true",
        help="Disable validation during training. Checkpoints are still saved.")
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the tqdm progress bar.")
    parser.add_argument("--tqdm-interval", type=float, default=1.0)
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help="Resume automatically, or pass a checkpoint path.")
    parser.add_argument(
        "--use-dataset2",
        nargs="?",
        const=True,
        default=None,
        type=str2bool,
        help="Use dtrain_dataset2_dropdup.json. Accepts true/false.")
    parser.add_argument(
        "--no-dataset2",
        action="store_true",
        help="Convenience alias for --use-dataset2 false.")
    parser.add_argument("--dataset1-ratio", type=int, default=3)
    parser.add_argument("--dataset2-ratio", type=int, default=5)
    parser.add_argument("--local_rank", "--local-rank", type=int, default=0)
    args = parser.parse_args()

    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)
    if args.no_dataset2:
        args.use_dataset2 = False
    return args


def main():
    args = parse_args()
    setup_cache_size_limit_of_dynamo()

    config_path = require_file(args.config, "--config")
    data_root = require_dir(args.data_root, "--data-root").resolve()
    use_dataset2 = resolve_use_dataset2(args)
    expected_files = validate_data_root(data_root, use_dataset2)

    cfg = Config.fromfile(config_path)
    apply_cli_options(cfg, args, data_root, use_dataset2)
    patched_config = Path(cfg.work_dir) / "patched_config.py"

    if is_main_process():
        Path(cfg.work_dir).mkdir(parents=True, exist_ok=True)
        cfg.dump(str(patched_config))
        print_launch_summary(cfg, args, data_root, expected_files,
                             patched_config, use_dataset2)

    runner = Runner.from_cfg(cfg)
    runner.train()


def apply_cli_options(cfg, args, data_root, use_dataset2):
    require_positive(args.image_size, "--image-size")
    require_positive(args.batch_size, "--batch-size")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be >= 0.")
    require_positive(args.dataset1_ratio, "--dataset1-ratio")
    require_positive(args.dataset2_ratio, "--dataset2-ratio")

    cfg.model_type = args.model_type
    cfg.backbone_type = args.backbone_type
    cfg.backbone_depth = args.backbone_depth
    cfg.pretrained = args.pretrained
    cfg.pretrained_checkpoint = args.pretrained_checkpoint
    cfg.image_size = args.image_size
    cfg.fold = args.fold
    cfg.seed = args.seed
    cfg.data_root = path_with_trailing_slash(data_root)
    cfg.work_dir = str(Path(args.work_dir))
    cfg.batch_size = args.batch_size
    cfg.num_workers = args.num_workers
    cfg.use_dataset2 = use_dataset2
    cfg.dataset1_ratio = args.dataset1_ratio
    cfg.dataset2_ratio = args.dataset2_ratio
    cfg.launcher = args.launcher

    if args.max_iters is not None:
        require_positive(args.max_iters, "--max-iters")
        cfg.max_iters = args.max_iters
        cfg.train_cfg.max_iters = args.max_iters
    if args.val_interval is not None:
        require_positive(args.val_interval, "--val-interval")
        cfg.val_interval = args.val_interval
        cfg.train_cfg.val_interval = args.val_interval
    if args.save_interval is not None:
        require_positive(args.save_interval, "--save-interval")
        cfg.save_interval = args.save_interval
        cfg.default_hooks.checkpoint.interval = args.save_interval

    if args.amp is True:
        cfg.amp = True
    elif "amp" not in cfg:
        cfg.amp = True
    patch_amp(cfg, bool(cfg.amp))

    pretrained = resolve_pretrained(args)
    patch_model(cfg, args.model_type, args.backbone_type,
                args.backbone_depth, pretrained)
    patch_image_size(cfg, args.image_size)
    patch_data(cfg, data_root, args.fold, use_dataset2, args.batch_size,
               args.num_workers, args.dataset1_ratio, args.dataset2_ratio)
    validate_sampler_cfg(cfg, args, use_dataset2)
    patch_logging_and_progress(cfg, args)
    if args.no_val:
        disable_validation(cfg)
    patch_resume(cfg, args.resume)

    cfg.randomness = dict(seed=args.seed, deterministic=False)
    set_random_seed(args.seed, deterministic=False)


def patch_model(cfg, model_type, backbone_type, backbone_depth, pretrained):
    patch_backbone_and_neck(cfg, backbone_type, backbone_depth)

    cfg.model.init_cfg = None
    cfg.model.test_cfg.rcnn.score_thr = cfg.score_thr
    cfg.model.test_cfg.rcnn.max_per_img = cfg.max_per_img
    apply_pretrained(cfg, pretrained)

    if model_type == "cascade_mask_rcnn":
        if backbone_type == "swin_s" and pretrained["preset"] == "strongest":
            raise ValueError(
                "--pretrained strongest is a Mask R-CNN Swin-S COCO checkpoint. "
                "Use --model-type mask_rcnn with --backbone-type swin_s, or "
                "provide a Cascade-compatible checkpoint via "
                "--pretrained-checkpoint.")
        cfg.model.type = "CascadeRCNN"
        cfg.model.roi_head = dict(
            type="CascadeRoIHead",
            num_stages=3,
            stage_loss_weights=[1.0, 0.5, 0.25],
            bbox_roi_extractor=copy.deepcopy(cfg.bbox_roi_extractor),
            bbox_head=copy.deepcopy(cfg.cascade_bbox_head),
            mask_roi_extractor=copy.deepcopy(cfg.mask_roi_extractor),
            mask_head=copy.deepcopy(cfg.mask_head),
        )
        cfg.model.train_cfg.rcnn = copy.deepcopy(cfg.cascade_rcnn_train_cfg)
    else:
        cfg.model.type = "MaskRCNN"
        cfg.model.roi_head = dict(
            type="StandardRoIHead",
            bbox_roi_extractor=copy.deepcopy(cfg.bbox_roi_extractor),
            bbox_head=copy.deepcopy(cfg.mask_rcnn_bbox_head),
            mask_roi_extractor=copy.deepcopy(cfg.mask_roi_extractor),
            mask_head=copy.deepcopy(cfg.mask_head),
        )
        cfg.model.train_cfg.rcnn = copy.deepcopy(cfg.mask_rcnn_rcnn_train_cfg)


def patch_backbone_and_neck(cfg, backbone_type, backbone_depth):
    if backbone_type == "swin_s":
        backbone = dict(
            type="SwinTransformer",
            embed_dims=96,
            depths=[2, 2, 18, 2],
            num_heads=[3, 6, 12, 24],
            window_size=7,
            mlp_ratio=4,
            qkv_bias=True,
            qk_scale=None,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.2,
            patch_norm=True,
            out_indices=(0, 1, 2, 3),
            with_cp=True,
            convert_weights=True,
            init_cfg=None)
        neck = copy.deepcopy(cfg.neck)
        neck.in_channels = [96, 192, 384, 768]
    else:
        backbone = copy.deepcopy(cfg.backbone)
        backbone.type = "ResNet"
        backbone.depth = backbone_depth
        backbone.init_cfg = None
        neck = copy.deepcopy(cfg.neck)
        neck.in_channels = [256, 512, 1024, 2048]

    cfg.backbone = copy.deepcopy(backbone)
    cfg.neck = copy.deepcopy(neck)
    cfg.model.backbone = copy.deepcopy(backbone)
    cfg.model.neck = copy.deepcopy(neck)


def resolve_pretrained(args):
    preset = args.pretrained
    checkpoint = args.pretrained_checkpoint

    if preset == "none" and checkpoint:
        preset = "strongest" if args.backbone_type == "swin_s" else "imagenet"

    if preset == "none":
        return dict(preset="none", checkpoint=None, load_mode=None)

    if preset == "strongest":
        if args.backbone_type != "swin_s":
            raise ValueError(
                "--pretrained strongest requires --backbone-type swin_s. "
                "For ResNet, use --pretrained imagenet or switch to Swin-S.")
        return dict(
            preset="strongest",
            checkpoint=checkpoint or SWIN_S_COCO_CHECKPOINT,
            load_mode="full_model")

    if preset == "imagenet":
        if args.backbone_type != "resnet":
            raise ValueError(
                "--pretrained imagenet is only wired for ResNet. "
                "For Swin-S, use --pretrained strongest.")
        return dict(
            preset="imagenet",
            checkpoint=checkpoint or f"torchvision://resnet{args.backbone_depth}",
            load_mode="backbone")

    raise ValueError(f"Unsupported pretrained preset: {preset}")


def apply_pretrained(cfg, pretrained):
    checkpoint = pretrained["checkpoint"]
    if not checkpoint:
        return

    if pretrained["load_mode"] == "full_model":
        cfg.model.init_cfg = dict(type="Pretrained", checkpoint=checkpoint)
        set_cfg_value(cfg.model.backbone, "init_cfg", None)
        return

    if pretrained["load_mode"] == "backbone":
        init_cfg = dict(type="Pretrained", checkpoint=checkpoint)
        set_cfg_value(cfg.model.backbone, "init_cfg", init_cfg)
        set_cfg_value(cfg.backbone, "init_cfg", copy.deepcopy(init_cfg))
        cfg.model.init_cfg = None
        return

    raise ValueError(f"Unsupported pretrained load mode: {pretrained['load_mode']}")


def patch_image_size(cfg, image_size):
    img_scale = (image_size, image_size)
    cfg.img_scale = img_scale
    patch_pipeline_scale(cfg.train_pipeline, img_scale)
    patch_pipeline_scale(cfg.test_pipeline, img_scale)


def patch_pipeline_scale(pipeline, img_scale):
    for transform in pipeline:
        if transform.type == "Resize":
            transform.scale = img_scale
        elif transform.type == "RandomRotateScaleCrop":
            transform.img_scale = img_scale


def patch_data(cfg, data_root, fold, use_dataset2, batch_size, num_workers,
               dataset1_ratio, dataset2_ratio):
    data_root_str = path_with_trailing_slash(data_root)
    image_root = str(data_root / "train")
    train_ann = f"dtrain{fold}i.json"
    val_ann = f"dval{fold}i.json"

    cfg.img_prefix = image_root
    patch_dataset(cfg.train_dataset1, data_root_str, train_ann, image_root,
                  cfg.train_pipeline)
    patch_dataset(cfg.train_dataset2, data_root_str,
                  "dtrain_dataset2_dropdup.json", image_root,
                  cfg.train_pipeline)

    cfg.train_dataloader.batch_size = batch_size
    cfg.train_dataloader.num_workers = num_workers
    cfg.train_dataloader.persistent_workers = num_workers > 0
    if use_dataset2:
        source_ratio = [dataset1_ratio, dataset2_ratio]
        sampler = build_train_sampler(batch_size, source_ratio)
        cfg.train_dataloader.sampler = sampler
        cfg.train_dataloader.dataset = dict(
            type="ConcatDataset",
            datasets=[
                copy.deepcopy(cfg.train_dataset1),
                copy.deepcopy(cfg.train_dataset2)
            ])
    else:
        cfg.train_dataloader.sampler = dict(type="DefaultSampler", shuffle=True)
        cfg.train_dataloader.dataset = copy.deepcopy(cfg.train_dataset1)

    patch_dataset(cfg.val_dataloader.dataset, data_root_str, val_ann,
                  image_root, cfg.test_pipeline)
    cfg.val_dataloader.num_workers = num_workers
    cfg.val_dataloader.persistent_workers = num_workers > 0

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

    # GroupMultiSourceSampler is designed for source-ratio batches such as
    # batch_size=8 with ratio 3:5. With an 8GB-friendly batch_size=1, the ratio
    # cannot be represented inside a batch and can stall or get killed before
    # training starts. Use a normal shuffled sampler over the concatenated data.
    return dict(type="DefaultSampler", shuffle=True)


def validate_sampler_cfg(cfg, args, use_dataset2):
    if not use_dataset2 or not is_main_process():
        return

    sampler = cfg.train_dataloader.sampler
    ratio_sum = args.dataset1_ratio + args.dataset2_ratio
    sampler_type = get_cfg_value(sampler, "type")
    if sampler_type == "DefaultSampler":
        print(
            "Sampler: DefaultSampler over dataset1+dataset2 "
            f"(batch_size={args.batch_size} cannot represent source ratio "
            f"{args.dataset1_ratio}:{args.dataset2_ratio}; "
            f"use batch_size multiple of {ratio_sum} for "
            "GroupMultiSourceSampler).")
    else:
        print(
            "Sampler: GroupMultiSourceSampler "
            f"source_ratio={get_cfg_value(sampler, 'source_ratio')}, "
            f"batch_size={get_cfg_value(sampler, 'batch_size')}")


def get_cfg_value(cfg, key, default=None):
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def set_cfg_value(cfg, key, value):
    if isinstance(cfg, dict):
        cfg[key] = value
    else:
        setattr(cfg, key, value)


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


def patch_amp(cfg, amp_enabled):
    if amp_enabled:
        cfg.optim_wrapper.type = "AmpOptimWrapper"
        cfg.optim_wrapper.loss_scale = "dynamic"
    else:
        cfg.optim_wrapper.type = "OptimWrapper"
        if "loss_scale" in cfg.optim_wrapper:
            del cfg.optim_wrapper["loss_scale"]


def patch_logging_and_progress(cfg, args):
    require_positive(args.log_interval, "--log-interval")
    if args.quiet_logger:
        cfg.default_hooks.logger.interval = max(
            int(cfg.train_cfg.max_iters) + 1, args.log_interval)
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


def disable_validation(cfg):
    cfg.val_cfg = None
    cfg.val_dataloader = None
    cfg.val_evaluator = None


def patch_resume(cfg, resume_arg):
    if resume_arg is None:
        cfg.resume = False
        return
    cfg.resume = True
    if resume_arg != "auto":
        checkpoint = require_file(resume_arg, "--resume")
        cfg.load_from = str(checkpoint)


def resolve_use_dataset2(args):
    if args.use_dataset2 is None:
        return True
    return bool(args.use_dataset2)


def validate_data_root(data_root, use_dataset2):
    expected_names = [
        "dtrain0i.json",
        "dval0i.json",
        "dtrain1i.json",
        "dval1i.json",
    ]
    if use_dataset2:
        expected_names.append("dtrain_dataset2_dropdup.json")

    paths = {}
    for name in expected_names:
        paths[name] = require_file(data_root / name, name)
    require_dir(data_root / "train", "train image directory")
    return paths


def print_launch_summary(cfg, args, data_root, expected_files, patched_config,
                         use_dataset2):
    train_ann = data_root / f"dtrain{args.fold}i.json"
    val_ann = data_root / f"dval{args.fold}i.json"
    dataset2_ann = expected_files.get("dtrain_dataset2_dropdup.json")
    print("Experiment: Exp03 configurable Mask/Cascade Mask R-CNN")
    print(f"Model type: {args.model_type}")
    if args.backbone_type == "swin_s":
        print("Backbone: Swin-S FPN")
    else:
        print(f"Backbone: ResNet-{args.backbone_depth} FPN")
    print(f"Image size: {args.image_size}")
    print(f"Batch size per GPU: {args.batch_size}")
    print(f"Num workers: {args.num_workers}")
    print(f"AMP enabled: {bool(cfg.amp)}")
    print(f"Progress bar enabled: {not args.no_progress}")
    print(f"Logger interval: {cfg.default_hooks.logger.interval}")
    print(f"Fold: {args.fold}")
    print(f"Seed: {args.seed}")
    print(f"Data root: {data_root}")
    print(f"Train annotation: {train_ann}")
    print(f"Val annotation: {val_ann}")
    print(f"Use dataset2: {use_dataset2}")
    if dataset2_ann is not None:
        print(f"Dataset2 annotation: {dataset2_ann}")
        print(f"Source ratio dataset1:dataset2 = "
              f"{args.dataset1_ratio}:{args.dataset2_ratio}")
    model_init = get_cfg_value(cfg.model, "init_cfg")
    backbone_init = get_cfg_value(get_cfg_value(cfg.model, "backbone", {}),
                                  "init_cfg")
    if cfg.get("pretrained_checkpoint"):
        print(f"Pretrained preset: {cfg.pretrained}")
        print(f"Pretrained checkpoint: {cfg.pretrained_checkpoint}")
    elif model_init:
        print(f"Pretrained preset: {cfg.pretrained}")
        print(f"Pretrained checkpoint: {get_cfg_value(model_init, 'checkpoint')}")
    elif backbone_init:
        print(f"Pretrained preset: {cfg.pretrained}")
        print(
            "Pretrained checkpoint: "
            f"{get_cfg_value(backbone_init, 'checkpoint')}")
    else:
        print("Pretrained weights: none")
    print(f"Max iters: {cfg.train_cfg.max_iters}")
    print(f"Val interval: {cfg.train_cfg.val_interval}")
    print(f"Validation enabled: {not args.no_val}")
    print(f"Save interval: {cfg.default_hooks.checkpoint.interval}")
    print(f"Work dir: {cfg.work_dir}")
    print(f"Patched config: {patched_config}")


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(
        "Boolean value expected: true/false, yes/no, 1/0.")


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
