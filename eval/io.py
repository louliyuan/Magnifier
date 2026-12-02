from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


ArrayReference = str | dict[str, str]


def _resolve_relative(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"array path is outside manifest directory: {value}") from error
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_array(root: Path, reference: ArrayReference) -> np.ndarray:
    """Load a relative .npy or .npz reference without pickle support."""
    if isinstance(reference, str):
        path_value = reference
        key = None
    elif isinstance(reference, dict):
        unknown = set(reference) - {"path", "key"}
        if unknown or "path" not in reference:
            raise ValueError(f"invalid array reference: {reference}")
        path_value = reference["path"]
        key = reference.get("key")
    else:
        raise TypeError(f"array reference must be a string or object, got {type(reference)}")

    path = _resolve_relative(root, path_value)
    if path.suffix == ".npy":
        if key is not None:
            raise ValueError("a key is only valid for .npz files")
        return np.load(path, allow_pickle=False)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if key is None:
                if len(archive.files) != 1:
                    raise ValueError(
                        f"{path.name} contains multiple arrays; provide a 'key'"
                    )
                key = archive.files[0]
            if key not in archive:
                raise KeyError(f"{key!r} not found in {path.name}")
            return np.asarray(archive[key])
    raise ValueError(f"unsupported array format: {path.suffix}; use .npy or .npz")


def load_frames(root: Path, reference: Any, *, label: str) -> list[np.ndarray]:
    """Load either a stacked array or a list of per-frame array references."""
    if isinstance(reference, list):
        if not reference:
            raise ValueError(f"{label} list cannot be empty")
        return [np.asarray(load_array(root, item)) for item in reference]

    array = np.asarray(load_array(root, reference))
    if array.ndim == 2:
        return [array]
    if array.ndim != 3:
        raise ValueError(f"{label} must be [H,W], [N,H,W], or a path list; got {array.shape}")
    return [array[index] for index in range(array.shape[0])]
