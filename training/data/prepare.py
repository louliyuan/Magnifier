"""Prepare one portable Stage-1 record from two calibrated RGB-D views."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from training.data.manifest import validate_record
from vggt_omega.highres.tiling import View, plan_tiles, prepare_views


def _principal_point_box(width: int, height: int, intrinsic: np.ndarray) -> tuple[int, int, int, int]:
    center_x, center_y = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    half_h = min(height / 2, center_y, height - center_y)
    half_w = min(width / 2, center_x, width - center_x)
    top = max(0, math.floor(center_y) - math.floor(half_h))
    left = max(0, math.floor(center_x) - math.floor(half_w))
    return left, top, min(width, left + 2 * math.floor(half_w)), min(height, top + 2 * math.floor(half_h))


def _remap_depth(depth: np.ndarray, valid: np.ndarray, transform: np.ndarray,
                 output_shape: tuple[int, int], padding: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        inverse = np.linalg.inv(transform)
    except np.linalg.LinAlgError as error:
        raise ValueError("singular source-to-model transform") from error
    y, x = np.indices(output_shape, dtype=np.float64)
    source = inverse @ np.stack((x.ravel(), y.ravel(), np.ones(x.size)))
    sx, sy = (source[:2] / source[2]).reshape(2, *output_shape)
    height, width = depth.shape
    inside = (sx >= -0.5) & (sx < width - 0.5) & (sy >= -0.5) & (sy < height - 0.5)
    ix = np.clip(np.rint(sx).astype(np.int64), 0, width - 1)
    iy = np.clip(np.rint(sy).astype(np.int64), 0, height - 1)
    values = depth[iy, ix]
    mask = inside & padding & valid[iy, ix] & np.isfinite(values) & (values > 0)
    return np.where(mask, values, 0).astype(np.float32), mask


def _world_from_depth(depth: np.ndarray, valid: np.ndarray, intrinsic: np.ndarray,
                      extrinsic: np.ndarray) -> np.ndarray:
    rotation, translation = extrinsic[:, :3], extrinsic[:, 3:4]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4):
        raise ValueError("extrinsics must be rigid world-to-camera matrices")
    y, x = np.indices(depth.shape, dtype=np.float64)
    rays = np.linalg.inv(intrinsic) @ np.stack((x.ravel(), y.ravel(), np.ones(x.size)))
    camera = rays * depth.ravel()
    world = np.linalg.solve(rotation, camera - translation).T.reshape(*depth.shape, 3).astype(np.float32)
    world[~valid] = 0
    return world


def prepare_record(image_paths: list[Path], depth_paths: list[Path], mask_paths: list[Path],
                   intrinsic_paths: list[Path], extrinsic_paths: list[Path], *,
                   resolution: int = 512, synthetic: bool = False) -> dict:
    """Apply two-view preprocessing and return a validated Stage-1 record."""
    inputs = (image_paths, depth_paths, mask_paths, intrinsic_paths, extrinsic_paths)
    if any(len(values) != 2 for values in inputs):
        raise ValueError("exactly two calibrated views are required")
    frames = []
    global_views, tile_views, source_sizes, crop_boxes = [], [], [], []
    for index, paths in enumerate(zip(*inputs)):
        image_path, depth_path, mask_path, intrinsic_path, extrinsic_path = map(Path, paths)
        with Image.open(image_path) as image:
            width, height = image.size
            if image.mode not in ("RGB", "RGBA", "L"):
                image.convert("RGB")
        depth = np.load(depth_path, allow_pickle=False).astype(np.float32, copy=False)
        mask = np.load(mask_path, allow_pickle=False).astype(bool, copy=False)
        intrinsic = np.load(intrinsic_path, allow_pickle=False).astype(np.float64, copy=False)
        extrinsic = np.load(extrinsic_path, allow_pickle=False).astype(np.float64, copy=False)
        if depth.shape != (height, width) or mask.shape != depth.shape:
            raise ValueError("RGB, depth, and mask resolutions must match")
        if intrinsic.shape != (3, 3) or extrinsic.shape != (3, 4) or not np.isfinite(intrinsic).all() or not np.isfinite(extrinsic).all():
            raise ValueError("invalid calibration arrays")
        mask = mask & np.isfinite(depth) & (depth > 0)
        frames.append((depth, mask, intrinsic, extrinsic))
        source_sizes.append((width, height))
        global_views.append(View(str(image_path), index, tile_box=_principal_point_box(width, height, intrinsic)))
        specs = plan_tiles([(width, height)], image_resolution=resolution, overlap=0.4, fixed_grid=(2, 2))
        if len(specs) != 4:
            raise RuntimeError("Stage-1 preprocessing requires four tiles per view")
        for spec in specs:
            crop_boxes.append(spec.crop_box)
            tile_views.append(View(str(image_path), index, spec.tile_id, spec.crop_box, spec.row, spec.col))

    global_images, global_meta = prepare_views(global_views, resolution, "balanced")
    tile_images, tile_meta = prepare_views(tile_views, resolution, "balanced")
    global_depths, global_masks, points, intrinsics, extrinsics = [], [], [], [], []
    for (depth, valid, intrinsic, extrinsic), meta in zip(frames, global_meta):
        mapped_depth, mapped_valid = _remap_depth(depth, valid, meta.transform, tuple(global_images.shape[-2:]), meta.valid_mask)
        mapped_intrinsic = meta.transform @ intrinsic
        global_depths.append(mapped_depth)
        global_masks.append(mapped_valid)
        points.append(_world_from_depth(mapped_depth, mapped_valid, mapped_intrinsic, extrinsic))
        intrinsics.append(mapped_intrinsic)
        extrinsics.append(extrinsic)

    tile_depths, tile_masks = [], []
    for meta in tile_meta:
        depth, valid, _, _ = frames[meta.parent_frame_id]
        mapped_depth, mapped_valid = _remap_depth(depth, valid, meta.transform, tuple(tile_images.shape[-2:]), meta.valid_mask)
        tile_depths.append(mapped_depth)
        tile_masks.append(mapped_valid)

    tensor = lambda values, dtype: torch.as_tensor(np.asarray(values), dtype=dtype)
    batch = {
        "images": global_images[None],
        "depths": tensor(global_depths, torch.float32)[None],
        "point_masks": tensor(global_masks, torch.bool)[None],
        "world_points": tensor(points, torch.float32)[None],
        "intrinsics": tensor(intrinsics, torch.float32)[None],
        "extrinsics": tensor(extrinsics, torch.float32)[None],
        "depth_train_mask": torch.tensor([all(mask.sum() >= 100 for mask in global_masks)]),
        "valid_seq_mask": torch.tensor([True]),
        "is_synthetic": torch.tensor([synthetic]),
    }
    sample = {
        "tile_images": tile_images,
        "parent_frame_id": torch.tensor([meta.parent_frame_id for meta in tile_meta], dtype=torch.long),
        "source_to_global": tensor([meta.transform for meta in global_meta], torch.float32),
        "source_to_tile": tensor([meta.transform for meta in tile_meta], torch.float32),
        "crop_boxes": tensor(crop_boxes, torch.float32),
        "source_sizes": tensor(source_sizes, torch.float32),
        "tile_depth": tensor(tile_depths, torch.float32),
        "tile_valid_mask": tensor(tile_masks, torch.bool),
    }
    record = {"batch": batch, "sample": sample}
    validate_record(record)
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, nargs=2, required=True)
    parser.add_argument("--depths", type=Path, nargs=2, required=True, help="aligned float depth .npy files")
    parser.add_argument("--masks", type=Path, nargs=2, required=True, help="aligned boolean/0-1 .npy files")
    parser.add_argument("--intrinsics", type=Path, nargs=2, required=True, help="3x3 K .npy files")
    parser.add_argument("--extrinsics", type=Path, nargs=2, required=True, help="3x4 world-to-camera .npy files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--synthetic", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    record = prepare_record(args.images, args.depths, args.masks, args.intrinsics, args.extrinsics,
                            resolution=args.resolution, synthetic=args.synthetic)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(record, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
