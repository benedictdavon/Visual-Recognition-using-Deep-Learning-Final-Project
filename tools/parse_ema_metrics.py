import argparse
import csv
import json
import math
import re
from pathlib import Path


MODEL_RE = r"(orig_model|ema_model\.[0-2])"
METRIC_RE = re.compile(
    rf"(?P<key>{MODEL_RE}/[A-Za-z0-9_@./-]+)\s*[:=]\s*"
    r"(?P<value>nan|inf|-inf|-?\d+(?:\.\d+)?(?:e[-+]?\d+)?)",
    re.IGNORECASE,
)
ITER_RE = re.compile(r"Iter\((?:val|test|train)\)\s*\[\s*(?P<iter>\d+)")
STEP_RE = re.compile(r'"(?:step|iter)"\s*:\s*(?P<iter>\d+)')


def parse_args():
    parser = argparse.ArgumentParser(
        description="Parse MultiEMA validation metrics from an MMEngine log.")
    parser.add_argument("--log-file", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    log_file = require_file(args.log_file, "--log-file")
    rows = parse_log_file(log_file)
    if not rows:
        raise RuntimeError(f"No EMA validation metrics found in {log_file}")

    rows = add_ranking_columns(rows)
    rows = sorted(rows, key=ranking_key)

    output_csv = Path(args.output_csv)
    output_json = Path(args.output_json)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    write_csv(rows, output_csv)

    best = clean_for_json(rows[0])
    with open(output_json, "w") as f:
        json.dump(best, f, indent=2)

    print(f"Saved validation history: {output_csv}")
    print(f"Saved best metric: {output_json}")
    print(
        "Best: "
        f"iteration={best.get('iteration')} "
        f"model={best.get('model_name')} "
        f"ema_id={best.get('ema_id')} "
        f"segm={best.get('rank_segm')} "
        f"bbox={best.get('rank_bbox')}")


def parse_log_file(log_file):
    latest_iteration = None
    records = {}
    for line in Path(log_file).read_text(errors="replace").splitlines():
        latest_iteration = update_iteration(line, latest_iteration)
        for match in METRIC_RE.finditer(line):
            full_key = match.group("key")
            model_name, metric_name = full_key.split("/", 1)
            value = parse_float(match.group("value"))
            iteration = latest_iteration
            key = (iteration, model_name)
            row = records.setdefault(
                key,
                dict(
                    iteration=iteration,
                    model_name=model_name,
                    ema_id=model_to_ema_id(model_name),
                ),
            )
            row[sanitize_metric_name(metric_name)] = value
    return list(records.values())


def update_iteration(line, current):
    iter_match = ITER_RE.search(line) or STEP_RE.search(line)
    if iter_match:
        return int(iter_match.group("iter"))
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return current
    if isinstance(obj, dict):
        if "step" in obj:
            return int(obj["step"])
        if "iter" in obj:
            return int(obj["iter"])
    return current


def add_ranking_columns(rows):
    ranked = []
    for row in rows:
        row = dict(row)
        row["rank_segm"] = best_segm_value(row)
        row["rank_bbox"] = best_bbox_value(row)
        ranked.append(row)
    return ranked


def ranking_key(row):
    return (
        metric_sort_key(row.get("rank_segm")),
        metric_sort_key(row.get("rank_bbox")),
        row.get("iteration") if row.get("iteration") is not None else math.inf,
        row.get("ema_id") if row.get("ema_id") is not None else math.inf,
    )


def metric_sort_key(value):
    if is_missing(value):
        return (1, 0.0)
    return (0, -float(value))


def best_segm_value(row):
    candidates = [
        "coco_segm_blood_vessel_mAP@60",
        "coco_segm_blood_vessel_precision",
        "coco_segm_mAP",
        "segm_blood_vessel_mAP@60",
        "segm_blood_vessel_precision",
        "segm_mAP_60",
        "segm_mAP",
        "segm/blood_vessel_mAP@60",
    ]
    return first_present(row, candidates)


def best_bbox_value(row):
    candidates = [
        "coco_bbox_blood_vessel_mAP@60",
        "coco_bbox_blood_vessel_precision",
        "coco_bbox_mAP",
        "bbox_blood_vessel_mAP@60",
        "bbox_blood_vessel_precision",
        "bbox_mAP_60",
        "bbox_mAP",
        "bbox/blood_vessel_mAP@60",
    ]
    return first_present(row, candidates)


def first_present(row, candidates):
    for key in candidates:
        if key in row and not is_missing(row[key]):
            return row[key]
    return None


def sanitize_metric_name(metric_name):
    return metric_name.replace("/", "_")


def model_to_ema_id(model_name):
    if model_name == "orig_model":
        return None
    return int(model_name.split(".")[-1])


def parse_float(value):
    return float(value)


def is_missing(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def write_csv(rows, output_csv):
    first_fields = ["iteration", "model_name", "ema_id", "rank_segm",
                    "rank_bbox"]
    extra_fields = sorted({
        key
        for row in rows
        for key in row
        if key not in first_fields
    })
    fieldnames = first_fields + extra_fields
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def clean_for_json(row):
    cleaned = {}
    for key, value in row.items():
        if is_missing(value):
            cleaned[key] = None
        elif isinstance(value, float) and math.isinf(value):
            cleaned[key] = None
        else:
            cleaned[key] = value
    return cleaned


def require_file(path, name):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{name} does not exist: {path}")
    return path


if __name__ == "__main__":
    main()
