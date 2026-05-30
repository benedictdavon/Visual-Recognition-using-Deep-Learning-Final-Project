import argparse
import copy
import itertools
import json
import shutil
import sys
from pathlib import Path

import mmcv
import mmengine
import numpy as np
import pandas as pd
import torch
from mmengine.config import Config
from mmengine.runner import Runner, load_checkpoint
from mmengine.structures.instance_data import InstanceData
from mmdet.evaluation import DumpDetResults  # noqa: F401
from mmdet.models.roi_heads.mask_heads.fcn_mask_head import _do_paste_mask
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from mmdet.structures.mask import encode_mask_results
from mmdet.utils import register_all_modules, setup_cache_size_limit_of_dynamo
import pycocotools.mask as mask_utils
from tqdm.auto import tqdm
from torchvision.ops import roi_align


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ensemble.wbf import apply_wbf
from src.inference.predictions import (
    decode_mask_at,
    load_predictions,
    normalize_instances,
    normalize_result,
    result_id,
    result_image_shape,
    results_have_masks,
    to_numpy,
    to_tensor,
    validate_prediction_alignment,
)
from src.submission.formatter import (
    VESSEL_LABEL,
    assert_submission_columns,
    count_submission_instances,
    encode_binary_mask,
    make_submission,
    maybe_dilate_mask,
    parse_submission_scores,
    summarize_submission,
    validate_submission,
)
from src.submission.variants import make_variant_name, variant_prefix
from src.utils.cli import (
    parse_float_list,
    parse_int_list,
    parse_optional_int_list,
    parse_weights,
    resolve_prediction_paths,
)
from src.utils.paths import optional_dir, optional_file, require_dir, require_file


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run HuBMAP inference/postprocessing dilation sweeps.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test-dir", required=True)
    parser.add_argument("--sample-submission", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prediction-pkl")
    parser.add_argument("--prediction-pkls")
    parser.add_argument("--weights")
    parser.add_argument("--wbf-iou-list", default="0.70")
    parser.add_argument("--score-thr-list", default="0.001")
    parser.add_argument("--max-per-img-list", default="300")
    parser.add_argument("--dilate-iters-list", default="0,1,2,4")
    parser.add_argument("--dilate-kernel", type=int, default=3)
    parser.add_argument("--mask-input-size", type=int, default=1440)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ann-file")
    parser.add_argument("--image-root")
    parser.add_argument("--eval-val", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    register_all_modules()
    setup_cache_size_limit_of_dynamo()

    config = require_file(args.config, "--config")
    checkpoint = require_file(args.checkpoint, "--checkpoint")
    test_dir = require_dir(args.test_dir, "--test-dir")
    sample_submission = require_file(args.sample_submission,
                                     "--sample-submission")
    ann_file = optional_file(args.ann_file, "--ann-file")
    image_root = optional_dir(args.image_root, "--image-root")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.dilate_kernel <= 0:
        raise ValueError("--dilate-kernel must be positive.")

    prediction_paths = resolve_prediction_paths(args)
    if not prediction_paths:
        output_pkl = output_dir / "baseline_predictions.pkl"
        run_direct_inference(
            config=config,
            checkpoint=checkpoint,
            test_dir=test_dir,
            output_pkl=output_pkl,
            output_dir=output_dir,
        )
        prediction_paths = [output_pkl]

    predictions = [load_predictions(path) for path in prediction_paths]
    weights = parse_weights(args.weights, len(predictions))
    wbf_iou_list = parse_float_list(args.wbf_iou_list, "--wbf-iou-list")
    score_thr_list = parse_float_list(args.score_thr_list, "--score-thr-list")
    max_per_img_list = parse_optional_int_list(args.max_per_img_list,
                                               "--max-per-img-list")
    dilate_iters_list = parse_int_list(args.dilate_iters_list,
                                       "--dilate-iters-list")

    eval_rows = []
    summary_rows = []
    first_submission = None
    default_submission = None
    use_wbf = len(predictions) > 1

    for wbf_iou, score_thr, max_per_img in itertools.product(
            wbf_iou_list, score_thr_list, max_per_img_list):
        if use_wbf:
            base_results = apply_wbf(
                predictions=predictions,
                weights=weights,
                iou_thr=wbf_iou,
                score_thr=score_thr,
                max_per_img=max_per_img,
            )
            base_pkl = output_dir / (
                f"predictions_{variant_prefix(True, wbf_iou, score_thr, max_per_img)}.pkl"
            )
            mmengine.dump(base_results, base_pkl)
        else:
            base_results = copy.deepcopy(predictions[0])

        if not results_have_masks(base_results):
            print("Predictions have no masks; regenerating masks from "
                  "--config/--checkpoint.")
            base_results = predict_masks_for_boxes(
                results=base_results,
                config=config,
                checkpoint=checkpoint,
                input_size=args.mask_input_size,
                device=args.device,
            )

        for dilate_iters in dilate_iters_list:
            variant_name = make_variant_name(
                use_wbf=use_wbf,
                wbf_iou=wbf_iou,
                score_thr=score_thr,
                max_per_img=max_per_img,
                dilate_iters=dilate_iters,
                simple=(len(wbf_iou_list) == 1 and len(score_thr_list) == 1
                        and len(max_per_img_list) == 1),
            )
            output_csv = output_dir / f"submission_{variant_name}.csv"
            make_submission(
                results=base_results,
                output_csv=output_csv,
                score_thr=score_thr,
                max_per_img=max_per_img,
                dilate_kernel=args.dilate_kernel,
                dilate_iters=dilate_iters,
            )
            validate_submission(output_csv, sample_submission)

            row = summarize_submission(output_csv)
            row.update(
                dict(
                    variant_name=variant_name,
                    dilation_setting=int(dilate_iters),
                    WBF_IoU=float(wbf_iou) if use_wbf else None,
                    score_threshold=float(score_thr),
                    max_per_img=max_per_img,
                    dilate_kernel=args.dilate_kernel,
                ))
            summary_rows.append(row)

            if default_submission is None and dilate_iters == 0:
                default_submission = output_csv
            if first_submission is None:
                first_submission = output_csv

            if args.eval_val:
                metric_row = evaluate_variant_if_possible(
                    results=base_results,
                    ann_file=ann_file,
                    image_root=image_root,
                    score_thr=score_thr,
                    max_per_img=max_per_img,
                    dilate_kernel=args.dilate_kernel,
                    dilate_iters=dilate_iters,
                    variant_name=variant_name,
                )
                if metric_row is not None:
                    eval_rows.append(metric_row)

    if default_submission is None:
        if first_submission is None:
            raise RuntimeError("No submission variant was generated.")
        default_submission = first_submission
        print("No dilate0 variant was generated; using the first generated "
              f"variant as submission.csv: {default_submission}")
    shutil.copy(default_submission, output_dir / "submission.csv")

    summary_csv = output_dir / "sweep_summary.csv"
    summary_json = output_dir / "sweep_summary.json"
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    with open(summary_json, "w") as f:
        json.dump(summary_rows, f, indent=2)

    if args.eval_val:
        metrics_csv = output_dir / "sweep_metrics.csv"
        pd.DataFrame(eval_rows).to_csv(metrics_csv, index=False)
        print(f"Saved metrics: {metrics_csv}")

    print(f"Saved summary: {summary_csv}")
    print(f"Saved summary: {summary_json}")
    print(f"Default submission: {output_dir / 'submission.csv'}")


def run_direct_inference(config, checkpoint, test_dir, output_pkl, output_dir):
    test_json = output_dir / "test.json"
    make_test_json(test_dir, test_json)

    cfg = Config.fromfile(config)
    cfg.load_from = str(checkpoint)
    cfg.work_dir = str(output_dir / "work_dir")
    patch_test_dataset(cfg, test_json, test_dir)
    cfg.test_evaluator = dict(type="DumpDetResults",
                              out_file_path=str(output_pkl))

    print(f"Running inference: {config} {checkpoint}")
    runner = Runner.from_cfg(cfg)
    runner.test()
    if not output_pkl.is_file():
        raise RuntimeError(f"Inference did not create expected PKL: {output_pkl}")


def make_test_json(test_dir, output_json):
    image_paths = sorted(Path(test_dir).glob("*.tif"))
    if not image_paths:
        raise FileNotFoundError(f"No .tif files found in test dir: {test_dir}")

    images = []
    for img_id, path in enumerate(image_paths):
        img = mmcv.imread(str(path))
        if img is None:
            raise ValueError(f"Could not read image: {path}")
        height, width = img.shape[:2]
        images.append(
            dict(
                id=img_id,
                width=int(width),
                height=int(height),
                file_name=path.name,
            ))

    coco = dict(
        info={},
        images=images,
        annotations=[],
        categories=[
            dict(id=0, name="blood_vessel"),
            dict(id=1, name="glomerulus"),
            dict(id=2, name="unsure"),
        ],
    )
    mmengine.dump(coco, output_json)


def patch_test_dataset(cfg, test_json, test_dir):
    dataset = cfg.test_dataloader.dataset
    while "dataset" in dataset:
        dataset = dataset["dataset"]

    dataset.data_root = ""
    dataset.ann_file = str(test_json)
    dataset.data_prefix = dict(img=str(test_dir))
    dataset.test_mode = True
    dataset.pipeline = strip_load_annotations(dataset.pipeline)


def strip_load_annotations(pipeline):
    return [
        step for step in pipeline
        if not (isinstance(step, dict) and step.get("type") == "LoadAnnotations")
    ]


def predict_masks_for_boxes(results, config, checkpoint, input_size, device):
    cfg = Config.fromfile(config)
    model = MODELS.build(cfg.model)
    load_checkpoint(model, str(checkpoint), map_location="cpu")
    model.eval()
    model.to(device)
    mask_model = select_mask_model(model)

    outputs = copy.deepcopy(results)
    for result in tqdm(outputs, desc="Predict masks"):
        add_masks_to_result(result, model, mask_model, input_size, device)
    return outputs


@torch.no_grad()
def add_masks_to_result(result, model, mask_model, input_size, device):
    img_path = result.get("img_path")
    if img_path is None:
        raise ValueError("Cannot regenerate masks without `img_path`.")

    img = mmcv.imread(img_path)
    if img is None:
        raise ValueError(f"Could not read image for mask prediction: {img_path}")
    orig_h, orig_w = img.shape[:2]
    resized = mmcv.imresize(img, (input_size, input_size))
    scale_x = input_size / orig_w
    scale_y = input_size / orig_h

    batch_data = dict(
        inputs=torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).to(device),
        data_samples=[
            DetDataSample(
                metainfo=dict(
                    img_id=result.get("img_id", 0),
                    ori_shape=(orig_h, orig_w),
                    img_shape=(input_size, input_size),
                    img_path=img_path,
                    scale_factor=(scale_x, scale_y),
                ))
        ],
    )
    batch_data = model.data_preprocessor(batch_data, False)
    batch_inputs = batch_data["inputs"]
    batch_data_samples = batch_data["data_samples"]
    batch_img_metas = [sample.metainfo for sample in batch_data_samples]
    img_feats = mask_model.extract_feat(batch_inputs)

    pred = result["pred_instances"]
    bboxes = to_tensor(pred.get("bboxes", []), device=device)
    scores = to_tensor(pred.get("scores", []), device=device)
    labels = to_tensor(pred.get("labels", []), device=device, dtype=torch.long)
    if bboxes.numel() == 0:
        pred["masks"] = []
        return

    scaled_bboxes = bboxes.clone()
    scaled_bboxes[:, 0::2] *= scale_x
    scaled_bboxes[:, 1::2] *= scale_y

    if hasattr(mask_model, "roi_head"):
        instance_data = InstanceData()
        instance_data.bboxes = scaled_bboxes
        instance_data.scores = scores
        instance_data.labels = labels
        results_list = mask_model.roi_head.predict_mask(
            img_feats,
            batch_img_metas,
            [instance_data],
            rescale=True,
        )
        out = results_list[0].cpu()
        pred["masks"] = encode_mask_results(out["masks"])
        return

    if hasattr(mask_model, "mask_head") and hasattr(mask_model, "strides"):
        mask_feats = []
        for stride, feat in zip(mask_model.strides, img_feats):
            roi_feats = roi_align(
                feat,
                [scaled_bboxes],
                mask_model.train_cfg.mask_roi_size,
                spatial_scale=1 / stride,
                sampling_ratio=0,
                aligned=True,
            )
            mask_feats.append(roi_feats)

        if mask_model.train_cfg.mask_pos_mode == "all":
            mask_feats = torch.cat(mask_feats)
        else:
            weight = mask_model.fpn_weight_relu(mask_model.fpn_weight)
            weight = weight / (weight.sum() + mask_model.eps)
            mask_feats = sum(mask_feat * w
                             for mask_feat, w in zip(mask_feats, weight))

        mask_pred = mask_model.mask_head(mask_feats)
        masks = _do_paste_mask(mask_pred, bboxes, orig_h, orig_w, False)[0] > 0
        pred["masks"] = masks.detach().cpu()
        return

    raise ValueError(
        f"Config model {type(mask_model).__name__} cannot regenerate masks "
        "from WBF boxes.")


def select_mask_model(model):
    if hasattr(model, "ema_models") and hasattr(model, "predict_on"):
        predict_on = model.predict_on
        if isinstance(predict_on, int):
            return model.ema_models[predict_on]
        return model.orig_model
    return model


def evaluate_variant_if_possible(results,
                                 ann_file,
                                 image_root,
                                 score_thr,
                                 max_per_img,
                                 dilate_kernel,
                                 dilate_iters,
                                 variant_name):
    if not ann_file:
        print("--eval-val was set but --ann-file is missing; skipping eval.")
        return None
    try:
        return evaluate_variant(
            results=results,
            ann_file=ann_file,
            image_root=image_root,
            score_thr=score_thr,
            max_per_img=max_per_img,
            dilate_kernel=dilate_kernel,
            dilate_iters=dilate_iters,
            variant_name=variant_name,
        )
    except Exception as exc:  # keep sweep outputs even if eval is unavailable
        print(f"Evaluation skipped for {variant_name}: {exc}")
        return dict(variant_name=variant_name, error=str(exc))


def evaluate_variant(results,
                     ann_file,
                     image_root,
                     score_thr,
                     max_per_img,
                     dilate_kernel,
                     dilate_iters,
                     variant_name):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO(ann_file)
    vessel_cat_id = get_vessel_category_id(coco_gt)
    image_map = build_coco_image_map(coco_gt)
    detections = []

    for result in results:
        key = result_id(result)
        coco_img_id = image_map.get(key)
        if coco_img_id is None:
            continue

        pred = result["pred_instances"]
        scores = to_numpy(pred.get("scores", []), dtype=np.float32)
        labels = to_numpy(pred.get("labels", []), dtype=np.int64)
        masks = pred.get("masks")
        if masks is None:
            continue

        order = np.argsort(-scores)
        if max_per_img is not None:
            order = order[:max_per_img]

        for idx in order:
            if int(labels[idx]) != VESSEL_LABEL or float(scores[idx]) < score_thr:
                continue
            mask = decode_mask_at(masks, int(idx))
            mask = maybe_dilate_mask(mask, dilate_kernel, dilate_iters)
            if int(mask.sum()) == 0:
                continue
            rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
            rle["counts"] = rle["counts"].decode("utf-8")
            bbox = mask_utils.toBbox(rle).astype(float).tolist()
            detections.append(
                dict(
                    image_id=int(coco_img_id),
                    category_id=int(vessel_cat_id),
                    bbox=bbox,
                    score=float(scores[idx]),
                    segmentation=rle,
                ))

    row = dict(variant_name=variant_name, detections=len(detections))
    if not detections:
        row.update(
            dict(
                bbox_mAP=None,
                bbox_mAP_50=None,
                bbox_mAP_75=None,
                segm_mAP=None,
                segm_mAP_50=None,
                segm_mAP_75=None,
            ))
        return row

    coco_dt = coco_gt.loadRes(detections)
    for iou_type, prefix in [("bbox", "bbox"), ("segm", "segm")]:
        evaluator = COCOeval(coco_gt, coco_dt, iou_type)
        evaluator.params.catIds = [vessel_cat_id]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        row[f"{prefix}_mAP"] = float(evaluator.stats[0])
        row[f"{prefix}_mAP_50"] = float(evaluator.stats[1])
        row[f"{prefix}_mAP_75"] = float(evaluator.stats[2])
    return row


def get_vessel_category_id(coco_gt):
    cats = coco_gt.loadCats(coco_gt.getCatIds())
    for cat in cats:
        if cat.get("name") == "blood_vessel":
            return cat["id"]
    for cat in cats:
        if cat.get("id") == 0:
            return 0
    if cats:
        return cats[0]["id"]
    raise ValueError("Annotation file has no categories.")


def build_coco_image_map(coco_gt):
    mapping = {}
    for img in coco_gt.loadImgs(coco_gt.getImgIds()):
        file_name = img.get("file_name", "")
        stem = Path(file_name).stem
        basename = Path(file_name).name
        mapping[str(img["id"])] = img["id"]
        mapping[stem] = img["id"]
        mapping[basename] = img["id"]
    return mapping


if __name__ == "__main__":
    main()
