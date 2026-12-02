from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as TF

from vggt_omega.utils.load_fn import (
    _balanced_target_shape,
    _load_rgb_image,
    _max_size_target_shape,
    _pad_images_to_common_size,
)


@dataclass(frozen=True)
class TileSpec:
    parent_frame_id: int
    tile_id: int
    row: int
    col: int
    crop_box: tuple[int, int, int, int]
    source_size: tuple[int, int]


@dataclass
class View:
    source_path: str
    frame_idx: int
    tile_idx: int | None = None
    tile_box: tuple[int, int, int, int] | None = None
    tile_row: int | None = None
    tile_col: int | None = None


@dataclass
class PreparedView:
    view: View
    tensor: torch.Tensor
    source_size: tuple[int, int]
    crop_box: tuple[int, int, int, int]
    resize_size: tuple[int, int]
    padding: tuple[int, int, int, int]
    valid_mask: np.ndarray
    transform: np.ndarray

    @property
    def parent_frame_id(self) -> int:
        return self.view.frame_idx

    @property
    def tile_id(self) -> int | None:
        return self.view.tile_idx

    @property
    def source_to_model(self) -> np.ndarray:
        return self.transform


def crop_box_for_supported_aspect(image: Image.Image) -> tuple[Image.Image, tuple[int, int, int, int]]:
    width, height = image.size
    box = _supported_aspect_crop_box(width, height)
    return image.crop(box), box


def _supported_aspect_crop_box(
    width: int, height: int, min_aspect_ratio: float = 0.5, max_aspect_ratio: float = 2.0
) -> tuple[int, int, int, int]:
    aspect = height / max(width, 1)
    if aspect < min_aspect_ratio:
        crop_width = min(width, max(1, int(round(height / min_aspect_ratio))))
        left = max((width - crop_width) // 2, 0)
        return left, 0, left + crop_width, height
    if aspect > max_aspect_ratio:
        crop_height = min(height, max(1, int(round(width * max_aspect_ratio))))
        top = max((height - crop_height) // 2, 0)
        return 0, top, width, top + crop_height
    return 0, 0, width, height


def prepare_views(
    views: list[View],
    image_resolution: int,
    mode: str,
    save_inputs: Path | None = None,
) -> tuple[torch.Tensor, list[PreparedView]]:
    to_tensor = TF.ToTensor()
    raw_tensors: list[torch.Tensor] = []
    metadata: list[PreparedView] = []
    cached_path: str | None = None
    cached_source: Image.Image | None = None
    try:
        for view in views:
            if cached_path != view.source_path:
                if cached_source is not None:
                    cached_source.close()
                cached_source = _load_rgb_image(view.source_path)
                cached_path = view.source_path
            assert cached_source is not None
            source = cached_source
            source_size = source.size
            if view.tile_box is None:
                image = source.copy()
                origin_x, origin_y = 0, 0
            else:
                image = source.crop(view.tile_box)
                origin_x, origin_y = view.tile_box[:2]
            cropped, crop_local = crop_box_for_supported_aspect(image)
            left, top, right, bottom = crop_local
            width, height = cropped.size
            aspect = height / max(width, 1)
            if mode == "balanced":
                target_h, target_w = _balanced_target_shape(aspect, image_resolution, 16)
            elif mode == "max_size":
                target_h, target_w = _max_size_target_shape(aspect, image_resolution, 16)
            else:
                raise ValueError(f"unsupported mode: {mode}")
            resized = cropped.resize((target_w, target_h), Image.Resampling.BICUBIC)
            tensor = to_tensor(resized)
            raw_tensors.append(tensor)
            metadata.append(
                PreparedView(
                    view=view,
                    tensor=tensor,
                    source_size=source_size,
                    crop_box=(origin_x + left, origin_y + top, origin_x + right, origin_y + bottom),
                    resize_size=(target_w, target_h),
                    padding=(0, 0, 0, 0),
                    valid_mask=np.ones((target_h, target_w), dtype=bool),
                    transform=np.eye(3, dtype=np.float64),
                )
            )
    finally:
        if cached_source is not None:
            cached_source.close()

    if not raw_tensors:
        raise ValueError("at least one view is required")
    shapes = {(int(t.shape[1]), int(t.shape[2])) for t in raw_tensors}
    padded = _pad_images_to_common_size(raw_tensors, shapes)
    max_h = max(int(t.shape[1]) for t in padded)
    max_w = max(int(t.shape[2]) for t in padded)
    for item, tensor in zip(metadata, padded):
        h_padding = max_h - item.tensor.shape[1]
        w_padding = max_w - item.tensor.shape[2]
        pad_top = h_padding // 2
        pad_bottom = h_padding - pad_top
        pad_left = w_padding // 2
        pad_right = w_padding - pad_left
        item.tensor = tensor
        item.padding = (pad_left, pad_top, pad_right, pad_bottom)
        item.valid_mask = np.zeros((max_h, max_w), dtype=bool)
        item.valid_mask[pad_top : max_h - pad_bottom, pad_left : max_w - pad_right] = True
        sx = item.resize_size[0] / max(item.crop_box[2] - item.crop_box[0], 1)
        sy = item.resize_size[1] / max(item.crop_box[3] - item.crop_box[1], 1)
        item.transform = np.array(
            [
                [sx, 0.0, sx * (0.5 - item.crop_box[0]) - 0.5 + pad_left],
                [0.0, sy, sy * (0.5 - item.crop_box[1]) - 0.5 + pad_top],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    batch = torch.stack([item.tensor for item in metadata])
    if save_inputs:
        save_inputs.mkdir(parents=True, exist_ok=True)
        for item in metadata:
            image = (item.tensor.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
            name = Path(item.view.source_path).stem
            suffix = f"_tile{item.view.tile_idx:02d}" if item.view.tile_idx is not None else ""
            Image.fromarray(image).save(save_inputs / f"{name}{suffix}.png")
    return batch, metadata


def tile_starts(length: int, count: int, overlap: float) -> tuple[int, list[int]]:
    if count < 1:
        raise ValueError("count must be positive")
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    size = min(length, max(1, int(math.ceil(length / (count - (count - 1) * overlap)))))
    step = max(1, int(round(size * (1 - overlap))))
    starts = [min(max(0, i * step), max(0, length - size)) for i in range(count)]
    starts[-1] = max(0, length - size)
    return size, sorted(set(starts))


def _effective_box(raw_box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    left, top, right, bottom = raw_box
    crop_left, crop_top, crop_right, crop_bottom = _supported_aspect_crop_box(right - left, bottom - top)
    return left + crop_left, top + crop_top, left + crop_right, top + crop_bottom


def _boxes_cover(source_size: tuple[int, int], boxes: list[tuple[int, int, int, int]]) -> bool:
    width, height = source_size
    if not boxes:
        return False
    x_edges = sorted({0, width, *(edge for box in boxes for edge in (box[0], box[2]))})
    y_edges = sorted({0, height, *(edge for box in boxes for edge in (box[1], box[3]))})
    for y0, y1 in zip(y_edges, y_edges[1:]):
        for x0, x1 in zip(x_edges, x_edges[1:]):
            if x0 == x1 or y0 == y1:
                continue
            if not any(box[0] <= x0 and x1 <= box[2] and box[1] <= y0 and y1 <= box[3] for box in boxes):
                return False
    return True


def _candidate_specs(
    parent_frame_id: int,
    source_size: tuple[int, int],
    rows: int,
    cols: int,
    overlap: float,
) -> list[TileSpec]:
    width, height = source_size
    tile_width, x_starts = tile_starts(width, cols, overlap)
    tile_height, y_starts = tile_starts(height, rows, overlap)
    specs = []
    tile_id = 0
    for row, y in enumerate(y_starts):
        for col, x in enumerate(x_starts):
            raw_box = (x, y, x + tile_width, y + tile_height)
            specs.append(TileSpec(parent_frame_id, tile_id, row, col, _effective_box(raw_box), source_size))
            tile_id += 1
    return specs


def _candidate_is_valid(
    specs: list[TileSpec],
    *,
    image_resolution: int,
    patch_size: int,
    max_source_to_model_scale: float,
) -> bool:
    if not _boxes_cover(specs[0].source_size, [spec.crop_box for spec in specs]):
        return False
    for spec in specs:
        left, top, right, bottom = spec.crop_box
        width = right - left
        height = bottom - top
        if width < 1 or height < 1:
            return False
        target_h, target_w = _balanced_target_shape(height / width, image_resolution, patch_size)
        if width / target_w > max_source_to_model_scale or height / target_h > max_source_to_model_scale:
            return False
    return True


def plan_tiles(
    source_sizes: list[tuple[int, int]],
    *,
    image_resolution: int,
    patch_size: int = 16,
    overlap: float = 0.2,
    max_source_to_model_scale: float = 8.0,
    max_tiles_per_frame: int = 64,
    fixed_grid: tuple[int, int] | None = None,
) -> list[TileSpec]:
    if not source_sizes:
        raise ValueError("source_sizes must not be empty")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if image_resolution <= 0 or image_resolution % patch_size != 0:
        raise ValueError("image_resolution must be positive and divisible by patch_size")
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    if max_source_to_model_scale <= 0 or max_tiles_per_frame < 1:
        raise ValueError("invalid scale or tile budget")
    if fixed_grid is not None:
        rows, cols = fixed_grid
        if rows < 1 or cols < 1 or rows * cols > max_tiles_per_frame:
            raise ValueError("fixed grid exceeds tile budget")
        candidates = [(rows, cols)]
    else:
        candidates = [
            (rows, cols)
            for tile_count in range(1, max_tiles_per_frame + 1)
            for rows in range(1, tile_count + 1)
            for cols in [tile_count // rows]
            if rows * cols == tile_count
        ]
    candidates = sorted(set(candidates), key=lambda item: (item[0] * item[1], item[0], item[1]))

    all_specs: list[TileSpec] = []
    for parent_frame_id, source_size in enumerate(source_sizes):
        selected = None
        for rows, cols in candidates:
            specs = _candidate_specs(parent_frame_id, source_size, rows, cols, overlap)
            if _candidate_is_valid(
                specs,
                image_resolution=image_resolution,
                patch_size=patch_size,
                max_source_to_model_scale=max_source_to_model_scale,
            ):
                selected = specs
                break
        if selected is None:
            raise ValueError(f"no valid tile plan for parent {parent_frame_id} and source size {source_size}")
        all_specs.extend(selected)
    return all_specs


def build_tile_groups(paths: list[Path], grid: int, overlap: float) -> tuple[list[list[View]], list[dict[str, object]]]:
    dimensions = []
    for path in paths:
        with Image.open(path) as image:
            dimensions.append(image.size)
    if len(set(dimensions)) != 1:
        raise RuntimeError(f"tile baseline requires equal source sizes, got {sorted(set(dimensions))}")
    width, height = dimensions[0]
    tile_width, x_starts = tile_starts(width, grid, overlap)
    tile_height, y_starts = tile_starts(height, grid, overlap)
    groups: list[list[View]] = []
    metadata: list[dict[str, object]] = []
    for row, y in enumerate(y_starts):
        for col, x in enumerate(x_starts):
            tile_id = row * grid + col
            box = (x, y, x + tile_width, y + tile_height)
            groups.append(
                [
                    View(str(path), frame_idx=i, tile_idx=tile_id, tile_box=box, tile_row=row, tile_col=col)
                    for i, path in enumerate(paths)
                ]
            )
            metadata.append({"tile_idx": tile_id, "row": row, "col": col, "crop_box": box, "source_size": (width, height)})
    return groups, metadata
