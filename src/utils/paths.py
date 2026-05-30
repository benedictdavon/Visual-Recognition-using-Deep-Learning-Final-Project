"""Path validation helpers."""

from pathlib import Path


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


def optional_file(path, name):
    if path is None:
        return None
    return require_file(path, name)


def optional_dir(path, name):
    if path is None:
        return None
    return require_dir(path, name)
