"""Prediction normalization helpers used by inference and ensembling."""

from pathlib import Path

import mmengine
import numpy as np
import torch
import pycocotools.mask as mask_utils


def load_predictions(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Prediction PKL does not exist: {path}")
    predictions = mmengine.load(path)
    if not isinstance(predictions, list) or len(predictions) == 0:
        raise ValueError(f"Prediction PKL must contain a non-empty list: {path}")
    return [normalize_result(result) for result in predictions]


def normalize_result(result):
    if isinstance(result, dict):
        out = dict(result)
        pred_instances = out.get("pred_instances")
    elif hasattr(result, "pred_instances"):
        out = dict(getattr(result, "metainfo", {}))
        pred_instances = result.pred_instances
    else:
        raise TypeError(f"Unsupported prediction result type: {type(result)}")

    if pred_instances is None:
        raise ValueError("Prediction result has no `pred_instances`.")
    out["pred_instances"] = normalize_instances(pred_instances)
    if "img_path" not in out:
        metainfo = getattr(result, "metainfo", {})
        if "img_path" in metainfo:
            out["img_path"] = metainfo["img_path"]
    if "img_id" not in out and "id" in out:
        out["img_id"] = out["id"]
    return out


def normalize_instances(instances):
    if isinstance(instances, dict):
        return dict(instances)
    if hasattr(instances, "keys"):
        return {key: instances[key] for key in instances.keys()}
    fields = {}
    for key in ["bboxes", "scores", "labels", "masks"]:
        if hasattr(instances, key):
            fields[key] = getattr(instances, key)
    return fields


def decode_mask_at(masks, idx):
    if torch.is_tensor(masks):
        return masks[idx].detach().cpu().numpy().astype(bool)
    if isinstance(masks, np.ndarray):
        return masks[idx].astype(bool)
    mask = masks[idx]
    if torch.is_tensor(mask):
        return mask.detach().cpu().numpy().astype(bool)
    if isinstance(mask, np.ndarray):
        return mask.astype(bool)
    if isinstance(mask, dict) and "counts" in mask:
        return mask_utils.decode(mask).astype(bool)
    raise TypeError(f"Unsupported mask type: {type(mask)}")


def to_numpy(value, dtype=None):
    if torch.is_tensor(value):
        arr = value.detach().cpu().numpy()
    elif hasattr(value, "cpu"):
        arr = value.cpu().numpy()
    else:
        arr = np.asarray(value)
    if dtype is not None:
        arr = arr.astype(dtype)
    return arr


def to_tensor(value, device, dtype=torch.float32):
    if torch.is_tensor(value):
        tensor = value.detach().to(device)
    else:
        tensor = torch.as_tensor(value, device=device)
    return tensor.to(dtype=dtype)


def result_id(result):
    img_path = result.get("img_path")
    if img_path:
        return Path(img_path).stem
    if "img_id" in result:
        return str(result["img_id"])
    raise ValueError("Could not infer result id.")


def result_image_shape(result):
    for key in ["ori_shape", "img_shape"]:
        shape = result.get(key)
        if shape is not None and len(shape) >= 2:
            return int(shape[0]), int(shape[1])

    img_path = result.get("img_path")
    if not img_path:
        raise ValueError("Could not infer image shape without img_path.")
    import mmcv

    img = mmcv.imread(img_path)
    if img is None:
        raise ValueError(f"Could not read image: {img_path}")
    height, width = img.shape[:2]
    return int(height), int(width)


def results_have_masks(results):
    if not results:
        return False
    return results[0].get("pred_instances", {}).get("masks") is not None


def validate_prediction_alignment(predictions):
    base_ids = [result_id(result) for result in predictions[0]]
    for idx, pred_list in enumerate(predictions[1:], start=1):
        ids = [result_id(result) for result in pred_list]
        if ids != base_ids:
            raise ValueError(
                f"Prediction PKL #{idx} image order/ids do not match the first PKL.")
