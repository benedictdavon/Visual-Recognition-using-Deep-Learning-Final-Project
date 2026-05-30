"""Kaggle submission formatting and validation helpers."""

import base64
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from pycocotools import _mask as coco_mask
from tqdm.auto import tqdm

from src.inference.predictions import (
    decode_mask_at,
    result_id,
    result_image_shape,
    to_numpy,
)


SUBMISSION_COLUMNS = ["id", "height", "width", "prediction_string"]
VESSEL_LABEL = 0


def encode_binary_mask(mask: np.ndarray) -> str:
    """Converts a binary mask into OID challenge encoding ascii text."""
    mask = np.asarray(mask).astype(np.bool_)
    mask = np.squeeze(mask)

    if len(mask.shape) != 2:
        raise ValueError(
            f"encode_binary_mask expects a 2d mask, received {mask.shape}")

    mask_to_encode = mask.reshape(mask.shape[0], mask.shape[1], 1)
    mask_to_encode = mask_to_encode.astype(np.uint8)
    mask_to_encode = np.asfortranarray(mask_to_encode)
    encoded_mask = coco_mask.encode(mask_to_encode)[0]["counts"]
    binary_str = zlib.compress(encoded_mask, zlib.Z_BEST_COMPRESSION)
    return base64.b64encode(binary_str).decode("utf-8")


def maybe_dilate_mask(mask, kernel_size, iterations):
    mask = np.asarray(mask).astype(bool)
    if iterations <= 0:
        return mask

    if kernel_size <= 0:
        raise ValueError("--dilate-kernel must be positive.")
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    dilated = cv2.dilate(mask.astype(np.uint8), kernel, iterations=iterations)
    return dilated.astype(bool)


def make_submission(results,
                    output_csv,
                    score_thr,
                    max_per_img,
                    dilate_kernel,
                    dilate_iters):
    rows = []

    for result in tqdm(results, desc=f"Submission {Path(output_csv).name}"):
        img_path = result.get("img_path")
        if not img_path:
            raise ValueError("Every result must include `img_path`.")

        img_id = result_id(result)
        height, width = result_image_shape(result)
        pred_instances = result["pred_instances"]

        scores = to_numpy(pred_instances.get("scores", []), dtype=np.float32)
        labels = to_numpy(pred_instances.get("labels", []), dtype=np.int64)
        masks = pred_instances.get("masks")
        if masks is None:
            raise ValueError(
                "Predictions do not contain masks. Use direct inference from a "
                "mask-capable model or let this script regenerate masks.")

        order = np.argsort(-scores)
        if max_per_img is not None:
            order = order[:max_per_img]

        instance_strings = []
        for idx in order:
            label = int(labels[idx])
            score = float(scores[idx])
            if label != VESSEL_LABEL or score < score_thr:
                continue

            mask = decode_mask_at(masks, int(idx))
            mask = maybe_dilate_mask(
                mask, kernel_size=dilate_kernel, iterations=dilate_iters)
            if int(mask.sum()) == 0:
                continue

            encoded_mask = encode_binary_mask(mask)
            instance_strings.append(f"0 {score} {encoded_mask}")

        rows.append(
            dict(
                id=img_id,
                height=height,
                width=width,
                prediction_string=" ".join(instance_strings),
            ))

    sub = pd.DataFrame(rows, columns=SUBMISSION_COLUMNS)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(output_csv, index=False)
    assert_submission_columns(output_csv)
    return sub


def validate_submission(output_csv, sample_submission):
    output_csv = Path(output_csv)
    sample_submission = Path(sample_submission)
    if not output_csv.is_file():
        raise FileNotFoundError(f"Output CSV does not exist: {output_csv}")
    if not sample_submission.is_file():
        raise FileNotFoundError(
            f"Sample submission does not exist: {sample_submission}")

    assert_submission_columns(output_csv)
    output = pd.read_csv(output_csv)
    sample = pd.read_csv(sample_submission)
    if "id" not in sample.columns:
        raise ValueError(f"Sample submission has no `id` column: {sample_submission}")

    output_ids = set(output["id"].astype(str))
    sample_ids = set(sample["id"].astype(str))
    missing = sorted(sample_ids - output_ids)
    extra = sorted(output_ids - sample_ids)
    if missing or extra:
        raise ValueError(
            f"Submission IDs do not match sample. Missing={missing[:5]} "
            f"Extra={extra[:5]}")
    return True


def summarize_submission(output_csv):
    sub = pd.read_csv(output_csv)
    prediction_strings = sub["prediction_string"].fillna("").astype(str)
    instance_counts = prediction_strings.apply(count_submission_instances)
    scores = []
    for prediction_string in prediction_strings:
        scores.extend(parse_submission_scores(prediction_string))

    summary = dict(
        output_csv=str(output_csv),
        number_of_images=int(len(sub)),
        number_of_non_empty_images=int((instance_counts > 0).sum()),
        total_predicted_instances=int(instance_counts.sum()),
        average_instances_per_image=float(instance_counts.mean()
                                          if len(instance_counts) else 0.0),
        score_min=float(np.min(scores)) if scores else None,
        score_mean=float(np.mean(scores)) if scores else None,
        score_max=float(np.max(scores)) if scores else None,
    )
    return summary


def count_submission_instances(prediction_string):
    prediction_string = str(prediction_string).strip()
    if not prediction_string:
        return 0
    tokens = prediction_string.split()
    if len(tokens) % 3 != 0:
        raise ValueError("Invalid prediction_string token count.")
    return len(tokens) // 3


def parse_submission_scores(prediction_string):
    prediction_string = str(prediction_string).strip()
    if not prediction_string:
        return []
    tokens = prediction_string.split()
    return [float(tokens[i + 1]) for i in range(0, len(tokens), 3)]


def assert_submission_columns(output_csv):
    columns = list(pd.read_csv(output_csv, nrows=0).columns)
    if columns != SUBMISSION_COLUMNS:
        raise ValueError(
            f"{output_csv} columns must be {SUBMISSION_COLUMNS}, got {columns}")
