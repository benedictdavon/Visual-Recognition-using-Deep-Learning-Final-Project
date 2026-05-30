"""Weighted Boxes Fusion helpers."""

import copy

import numpy as np
import torch
from tqdm.auto import tqdm

from src.inference.predictions import to_numpy, validate_prediction_alignment


SCALER = 10000.0


def apply_wbf(predictions, weights, iou_thr, score_thr, max_per_img):
    try:
        from ensemble_boxes import weighted_boxes_fusion
    except ImportError as exc:
        raise ImportError(
            "WBF mode requires ensemble-boxes. Rebuild the Docker image or run "
            "`python -m pip install ensemble-boxes`.") from exc

    if len(predictions) < 2:
        raise ValueError("WBF requires at least two prediction PKLs.")
    if len(weights) != len(predictions):
        raise ValueError(
            f"Expected {len(predictions)} WBF weights, got {len(weights)}.")

    validate_prediction_alignment(predictions)
    ensemble_result = copy.deepcopy(predictions[0])

    for img_idx, result_group in enumerate(
            tqdm(zip(*predictions),
                 total=len(predictions[0]),
                 desc=f"WBF iou={iou_thr:g} score={score_thr:g}")):
        boxes_list = []
        scores_list = []
        labels_list = []

        for result in result_group:
            pred = result["pred_instances"]
            boxes = to_numpy(pred.get("bboxes", []), dtype=np.float32)
            scores = to_numpy(pred.get("scores", []), dtype=np.float32)
            labels = to_numpy(pred.get("labels", []), dtype=np.int64)
            boxes_list.append((boxes / SCALER).tolist())
            scores_list.append(scores.tolist())
            labels_list.append(labels.tolist())

        boxes, scores, labels = weighted_boxes_fusion(
            boxes_list,
            scores_list,
            labels_list,
            weights=weights,
            iou_thr=iou_thr,
            skip_box_thr=score_thr,
            conf_type="avg",
        )

        boxes = np.asarray(boxes, dtype=np.float32)
        scores = np.asarray(scores, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int64)
        order = np.argsort(-scores)
        if max_per_img is not None:
            order = order[:max_per_img]

        boxes = boxes[order] * SCALER
        scores = scores[order]
        labels = labels[order]

        ensemble_result[img_idx]["pred_instances"] = dict(
            bboxes=torch.from_numpy(boxes).float(),
            scores=torch.from_numpy(scores).float(),
            labels=torch.from_numpy(labels).long(),
        )

    return ensemble_result
