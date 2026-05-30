"""Shared command-line parsing helpers."""

from pathlib import Path


def resolve_prediction_paths(args):
    if args.prediction_pkl and args.prediction_pkls:
        raise ValueError("Use only one of --prediction-pkl or --prediction-pkls.")
    if args.prediction_pkl:
        return [Path(args.prediction_pkl)]
    if args.prediction_pkls:
        return [Path(path) for path in split_csv(args.prediction_pkls)]
    return []


def parse_weights(weights_arg, count):
    if weights_arg is None:
        return [1.0] * count
    weights = parse_float_list(weights_arg, "--weights")
    if len(weights) != count:
        raise ValueError(f"--weights has {len(weights)} values but {count} PKLs.")
    return weights


def parse_float_list(value, name):
    try:
        values = [float(item) for item in split_csv(value)]
    except ValueError as exc:
        raise ValueError(f"{name} must be a comma-separated float list.") from exc
    if not values:
        raise ValueError(f"{name} cannot be empty.")
    return values


def parse_int_list(value, name):
    try:
        values = [int(item) for item in split_csv(value)]
    except ValueError as exc:
        raise ValueError(f"{name} must be a comma-separated integer list.") from exc
    if not values:
        raise ValueError(f"{name} cannot be empty.")
    return values


def parse_optional_int_list(value, name):
    values = []
    for item in split_csv(value):
        if item.lower() in {"none", "null"}:
            values.append(None)
        else:
            try:
                values.append(int(item))
            except ValueError as exc:
                raise ValueError(
                    f"{name} must contain integers or `None`.") from exc
    if not values:
        raise ValueError(f"{name} cannot be empty.")
    return values


def split_csv(value):
    return [item.strip() for item in value.split(",") if item.strip()]
