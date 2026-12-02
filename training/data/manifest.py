"""Portable preprocessed sample manifest for Magnifier training."""
from __future__ import annotations

import json
from pathlib import Path

import torch

_BATCH_KEYS = {
    "images", "depths", "point_masks", "world_points", "intrinsics", "extrinsics",
    "depth_train_mask", "valid_seq_mask", "is_synthetic",
}
_SAMPLE_KEYS = {
    "tile_images", "parent_frame_id", "source_to_global", "source_to_tile",
    "crop_boxes", "source_sizes", "tile_depth", "tile_valid_mask",
}


def _finite(value: torch.Tensor) -> bool:
    return not value.is_floating_point() or bool(torch.isfinite(value).all())


def validate_record(record: dict) -> None:
    """Validate the tensor contract consumed by both public training stages."""
    if not isinstance(record, dict) or set(record) != {"batch", "sample"}:
        raise ValueError("a training record must contain exactly 'batch' and 'sample'")
    batch, sample = record["batch"], record["sample"]
    if not isinstance(batch, dict) or not isinstance(sample, dict):
        raise ValueError("batch and sample must be dictionaries")
    if not _BATCH_KEYS.issubset(batch) or not _SAMPLE_KEYS.issubset(sample):
        raise ValueError("training record is missing required tensors")
    if any(not isinstance(value, torch.Tensor) for value in batch.values()):
        raise ValueError("batch values must be tensors")
    if any(not isinstance(sample[key], torch.Tensor) for key in _SAMPLE_KEYS):
        raise ValueError("required sample values must be tensors")

    images = batch["images"]
    if images.ndim != 5 or images.shape[0] != 1 or images.shape[1] != 2 or images.shape[2] != 3:
        raise ValueError("images must have shape (1, 2, 3, H, W)")
    b, views, _, height, width = images.shape
    masks = batch["point_masks"]
    if batch["depths"].shape != (b, views, height, width) or masks.shape != batch["depths"].shape:
        raise ValueError("depth and point-mask shapes must match the global images")
    if batch["world_points"].shape != (*masks.shape, 3):
        raise ValueError("world_points must have shape (1, 2, H, W, 3)")
    if batch["intrinsics"].shape != (b, views, 3, 3) or batch["extrinsics"].shape != (b, views, 3, 4):
        raise ValueError("invalid camera tensor shapes")
    if masks.dtype != torch.bool:
        raise ValueError("point_masks must be boolean")
    for key in ("depth_train_mask", "valid_seq_mask", "is_synthetic"):
        if batch[key].dtype != torch.bool or batch[key].shape != (b,):
            raise ValueError(f"{key} must be a boolean tensor of shape (1,)")
    if not bool(batch["depth_train_mask"].all() and batch["valid_seq_mask"].all()):
        raise ValueError("every released Stage-1 record must be eligible for training")
    if bool((masks.flatten(2).sum(-1) < 100).any()) or bool((batch["depths"][masks] <= 0).any()):
        raise ValueError("insufficient or non-positive global depth supervision")

    tiles = sample["tile_images"]
    if tiles.ndim != 4 or tiles.shape[1] != 3 or len(tiles) < views:
        raise ValueError("tile_images must have shape (T, 3, h, w)")
    tile_count, tile_h, tile_w = len(tiles), tiles.shape[-2], tiles.shape[-1]
    parents = sample["parent_frame_id"]
    if parents.dtype != torch.long or parents.shape != (tile_count,) or bool(((parents < 0) | (parents >= views)).any()):
        raise ValueError("invalid parent_frame_id")
    if {int(value) for value in parents.tolist()} != set(range(views)):
        raise ValueError("every global view must own at least one tile")
    expected = {
        "source_to_global": (views, 3, 3), "source_to_tile": (tile_count, 3, 3),
        "crop_boxes": (tile_count, 4), "source_sizes": (views, 2),
        "tile_depth": (tile_count, tile_h, tile_w),
        "tile_valid_mask": (tile_count, tile_h, tile_w),
    }
    for key, shape in expected.items():
        if sample[key].shape != shape:
            raise ValueError(f"{key} has shape {tuple(sample[key].shape)}, expected {shape}")
    if sample["tile_valid_mask"].dtype != torch.bool:
        raise ValueError("tile_valid_mask must be boolean")
    valid_counts = sample["tile_valid_mask"].flatten(1).sum(-1)
    for parent in range(views):
        if not bool((valid_counts[parents == parent] >= 100).any()):
            raise ValueError("each parent view needs an eligible supervised tile")
    for values in (batch.values(), (sample[key] for key in _SAMPLE_KEYS)):
        if any(not _finite(value) for value in values):
            raise ValueError("training record contains non-finite tensors")


class Stage1ManifestDataset:
    """Load deterministic, preprocessed two-view records listed by a JSON manifest."""

    def __init__(self, manifest: str | Path):
        self.manifest_path = Path(manifest).expanduser().resolve()
        data = json.loads(self.manifest_path.read_text())
        if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("samples"), list):
            raise ValueError("manifest must contain version=1 and a samples list")
        self.entries = data["samples"]
        if not self.entries:
            raise ValueError("manifest contains no samples")
        ids = []
        for entry in self.entries:
            if not isinstance(entry, dict) or set(entry) != {"id", "path"}:
                raise ValueError("each sample entry must contain exactly id and path")
            if not isinstance(entry["id"], str) or not entry["id"] or entry["id"] in ids:
                raise ValueError("sample ids must be unique non-empty strings")
            path = (self.manifest_path.parent / entry["path"]).resolve()
            if not path.is_relative_to(self.manifest_path.parent) or not path.is_file():
                raise ValueError(f"sample path is missing or outside the manifest directory: {entry['path']}")
            ids.append(entry["id"])
        self.groups = [{"id": entry["id"], "path": entry["path"]} for entry in self.entries]

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict:
        entry = self.entries[index]
        path = (self.manifest_path.parent / entry["path"]).resolve()
        record = torch.load(path, map_location="cpu", weights_only=True)
        validate_record(record)
        return record
