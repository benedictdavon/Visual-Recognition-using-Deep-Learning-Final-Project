import argparse
import csv
import json
import math
import re
from pathlib import Path


VALUE_RE = r"nan|inf|-inf|-?\d+(?:\.\d+)?(?:e[-+]?\d+)?"
METRIC_RE = re.compile(
    rf"(?P<key>(?:bbox|segm)[A-Za-z0-9_@./-]*)\s*[:=]\s*"
    rf"(?P<value>{VALUE_RE})",
    re.IGNORECASE,
)
COPYPASTE_RE = re.compile(
    rf"(?P<metric>bbox|segm)_mAP_copypaste:\s+"
    rf"(?P<values>{VALUE_RE}(?:\s+{VALUE_RE}){{5}})",
    re.IGNORECASE,
)
ITER_RE = re.compile(r"Iter\((?:val|test)\)\s*\[\s*(?P<iter>\d+)")
STEP_RE = re.compile(r'"(?:step|iter)"\s*:\s*(?P<iter>\d+)')


def parse_args():
    parser = argparse.ArgumentParser(
        description="Parse Mask/Cascade Mask R-CNN validation metrics.")
    parser.add_argument("--log-file", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    log_file = require_file(args.log_file, "--log-file")
    rows = parse_log_file(log_file)
    if not rows:
        raise RuntimeError(f"No validation metrics found in {log_file}")

    rows = [add_rank_fields(row) for row in rows]
    rows = sorted(rows, key=lambda row: row.get("iteration") or math.inf)
    best = min(rows, key=ranking_key)

    output_csv = Path(args.output_csv)
    output_json = Path(args.output_json)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    write_csv(rows, output_csv)

    with open(output_json, "w") as f:
        json.dump(clean_for_json(best), f, indent=2)

    print(f"Saved validation history: {output_csv}")
    print(f"Saved best metric: {output_json}")
    print(
        "Best: "
        f"iteration={best.get('iteration')} "
        f"segm={best.get('rank_segm')} "
        f"bbox={best.get('rank_bbox')}")


def parse_log_file(log_file):
    latest_iteration = None
    records = {}
    for line in Path(log_file).read_text(errors="replace").splitlines():
        latest_iteration = update_iteration(line, latest_iteration)
        metrics = parse_metrics_from_line(line)
        if not metrics:
            continue
        iteration = latest_iteration
        row = records.setdefault(iteration, dict(iteration=iteration))
        row.update(metrics)
    return list(records.values())


def parse_metrics_from_line(line):
    metrics = {}

    for match in COPYPASTE_RE.finditer(line):
        metric = match.group("metric").lower()
        values = [parse_float(value) for value in match.group("values").split()]
        names = ["mAP", "mAP_50", "mAP_75", "mAP_s", "mAP_m", "mAP_l"]
        for name, value in zip(names, values):
            metrics[f"{metric}_{name}"] = value

    for match in METRIC_RE.finditer(line):
        key = sanitize_metric_name(match.group("key"))
        value = parse_float(match.group("value"))
        metrics[key] = value

    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        obj = None
    if isinstance(obj, dict):
        for key, value in obj.items():
            if not isinstance(key, str):
                continue
            if not (key.startswith("bbox") or key.startswith("segm")):
                continue
            if isinstance(value, (int, float)):
                metrics[sanitize_metric_name(key)] = float(value)

    return metrics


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


def add_rank_fields(row):
    row = dict(row)
    row["rank_segm"] = best_segm_value(row)
    row["rank_bbox"] = best_bbox_value(row)
    return row


def ranking_key(row):
    return (
        metric_sort_key(row.get("rank_segm")),
        metric_sort_key(row.get("rank_bbox")),
        row.get("iteration") if row.get("iteration") is not None else math.inf,
    )


def metric_sort_key(value):
    if is_missing(value):
        return (1, 0.0)
    return (0, -float(value))


def best_segm_value(row):
    candidates = [
        "segm_blood_vessel_mAP@60",
        "segm_mAP_60",
        "segm_mAP",
        "segm_mAP_50",
    ]
    return first_present(row, candidates)


def best_bbox_value(row):
    candidates = [
        "bbox_blood_vessel_mAP@60",
        "bbox_mAP_60",
        "bbox_mAP",
        "bbox_mAP_50",
    ]
    return first_present(row, candidates)


def first_present(row, candidates):
    for key in candidates:
        if key in row and not is_missing(row[key]):
            return row[key]
    return None


def sanitize_metric_name(metric_name):
    return metric_name.replace("/", "_")


def parse_float(value):
    return float(value)


def is_missing(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def write_csv(rows, output_csv):
    first_fields = ["iteration", "rank_segm", "rank_bbox"]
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
