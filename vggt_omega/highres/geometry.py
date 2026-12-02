"""Pixel-space geometry and conservative residual blending for high resolution inference.

All transforms in this module map pixel-center coordinates in the convention
``(u, v)``.  The affine matrices therefore include the half-pixel translation
when a resize changes the pixel-center spacing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import torch
import torch.nn.functional as F


def _as_float_tensor(value: torch.Tensor | Sequence[float], *, device: torch.device | None = None) -> torch.Tensor:
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    return tensor.to(device=device, dtype=torch.float32)


def transform_pixels(transform: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """Apply a homogeneous 3x3 pixel transform to ``(..., 2)`` coordinates."""

    matrix = _as_float_tensor(transform, device=xy.device)
    points = _as_float_tensor(xy)
    if matrix.shape[-2:] != (3, 3) or points.shape[-1] != 2:
        raise ValueError("transform must end in (3, 3) and xy must end in (2,)")
    homogeneous = F.pad(points, (0, 1), value=1.0)
    if matrix.ndim == 2:
        mapped = homogeneous @ matrix.transpose(-1, -2)
    else:
        if matrix.shape[:-2] != homogeneous.shape[:-1][: matrix.ndim - 2]:
            if homogeneous.ndim == matrix.ndim - 1:
                homogeneous = homogeneous.unsqueeze(-2)
            elif matrix.ndim != 3 or homogeneous.ndim != 2:
                raise ValueError("batched transform and xy shapes are incompatible")
        mapped = torch.matmul(homogeneous, matrix.transpose(-1, -2))
    denominator = mapped[..., 2:3]
    if torch.any(denominator == 0):
        raise ValueError("pixel transform maps a point to the projective horizon")
    return mapped[..., :2] / denominator


def derive_tile_intrinsics(
    K_global: torch.Tensor,
    source_to_global: torch.Tensor,
    source_to_tile: torch.Tensor,
) -> torch.Tensor:
    """Derive tile intrinsics from the source-to-global and source-to-tile maps."""

    global_intrinsics = _as_float_tensor(K_global)
    source_to_global = _as_float_tensor(source_to_global, device=global_intrinsics.device)
    source_to_tile = _as_float_tensor(source_to_tile, device=global_intrinsics.device)
    if global_intrinsics.shape[-2:] != (3, 3) or source_to_global.shape[-2:] != (3, 3) or source_to_tile.shape[-2:] != (3, 3):
        raise ValueError("all geometry matrices must be 3x3")
    return source_to_tile @ torch.linalg.inv(source_to_global) @ global_intrinsics


def make_source_to_output(source_size: tuple[int, int], output_max_side: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """Create a half-pixel-aware source-to-output resize transform.

    ``source_size`` is ``(width, height)``.  The output is not upsampled: the
    longer source side is at most ``output_max_side``.  The returned output
    shape is ``(height, width)``.
    """

    source_width, source_height = (int(source_size[0]), int(source_size[1]))
    if source_width < 1 or source_height < 1:
        raise ValueError("source_size must be positive")
    if output_max_side < 1:
        raise ValueError("output_max_side must be positive")
    scale = min(1.0, float(output_max_side) / max(source_width, source_height))
    # Use the plan's deterministic round-half-up rule rather than Python's
    # banker rounding at exact .5 ties.
    output_width = max(1, int(math.floor(source_width * scale + 0.5)))
    output_height = max(1, int(math.floor(source_height * scale + 0.5)))
    scale_x = output_width / source_width
    scale_y = output_height / source_height
    transform = torch.tensor(
        [
            [scale_x, 0.0, (scale_x - 1.0) * 0.5],
            [0.0, scale_y, (scale_y - 1.0) * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    return transform, (output_height, output_width)


def _sampling_grid(
    output_to_input: torch.Tensor,
    output_hw: tuple[int, int],
    input_hw: tuple[int, int],
    *,
    device: torch.device,
) -> torch.Tensor:
    output_height, output_width = output_hw
    input_height, input_width = input_hw
    if output_height < 1 or output_width < 1 or input_height < 1 or input_width < 1:
        raise ValueError("sampling shapes must be positive")
    y, x = torch.meshgrid(
        torch.arange(output_height, dtype=torch.float32, device=device),
        torch.arange(output_width, dtype=torch.float32, device=device),
        indexing="ij",
    )
    xy = torch.stack((x, y), dim=-1)
    input_xy = transform_pixels(output_to_input, xy)
    grid_x = 2.0 * (input_xy[..., 0] + 0.5) / input_width - 1.0
    grid_y = 2.0 * (input_xy[..., 1] + 0.5) / input_height - 1.0
    return torch.stack((grid_x, grid_y), dim=-1)


def _canonical_image(values: torch.Tensor) -> tuple[torch.Tensor, callable]:
    if values.ndim == 2:
        return values[None, None], lambda output: output[0, 0]
    if values.ndim == 3:
        return values[None], lambda output: output[0]
    if values.ndim == 4:
        return values, lambda output: output
    raise ValueError("values must have shape (H, W), (C, H, W), or (B, C, H, W)")


def sample_with_pixel_transform(
    values: torch.Tensor,
    output_to_input: torch.Tensor,
    output_hw: tuple[int, int],
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample values using ``grid_sample`` and an output-to-input pixel map."""

    image, restore = _canonical_image(values)
    image = image.float()
    _, _, input_height, input_width = image.shape
    grid = _sampling_grid(output_to_input, output_hw, (input_height, input_width), device=image.device)
    sampled = F.grid_sample(image, grid[None], mode="bilinear", padding_mode="zeros", align_corners=False)
    if valid_mask is not None:
        mask_image, _ = _canonical_image(valid_mask.to(device=image.device, dtype=torch.float32))
        if mask_image.shape[0] not in (1, image.shape[0]) or mask_image.shape[1] != 1:
            raise ValueError("valid_mask must be (H, W), (1, H, W), or (B, 1, H, W)")
        if mask_image.shape[0] == 1 and image.shape[0] != 1:
            mask_image = mask_image.expand(image.shape[0], -1, -1, -1)
        sampled_mask = F.grid_sample(mask_image, grid[None].expand(mask_image.shape[0], -1, -1, -1), mode="nearest", padding_mode="zeros", align_corners=False)
        sampled = sampled * (sampled_mask > 0.5)
    return restore(sampled)


def _edge_weights(height: int, width: int, min_weight: float, device: torch.device) -> torch.Tensor:
    y, x = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=device),
        torch.arange(width, dtype=torch.float32, device=device),
        indexing="ij",
    )
    distance = torch.minimum(torch.minimum(x + 0.5, width - x - 0.5), torch.minimum(y + 0.5, height - y - 0.5))
    ramp = (distance / max(1.0, 0.1 * min(height, width))).clamp(0.0, 1.0)
    return min_weight + (1.0 - min_weight) * ramp


def _resolve_output_hw(output_hws: Sequence[tuple[int, int]] | Mapping[int, tuple[int, int]], parent_id: int) -> tuple[int, int]:
    output_hw = output_hws[parent_id] if not isinstance(output_hws, Mapping) else output_hws[parent_id]
    return int(output_hw[0]), int(output_hw[1])


def blend_log_residuals(
    residuals: Sequence[torch.Tensor],
    tile_to_output: Sequence[torch.Tensor],
    valid_masks: Sequence[torch.Tensor],
    parent_frame_id: Sequence[int] | torch.Tensor,
    output_hws: Sequence[tuple[int, int]] | Mapping[int, tuple[int, int]],
    *,
    min_weight: float = 1e-3,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Blend tile log-depth residuals into one tensor and coverage mask per parent.

    ``tile_to_output`` maps tile model pixels to the unified output pixels.  A
    fixed edge-gradient weight is used in overlaps; invalid, non-finite, and
    out-of-bounds samples contribute no weight.  Parents without tiles return
    zero residual and false coverage.
    """

    if not 0.0 < min_weight <= 1.0:
        raise ValueError("min_weight must be in (0, 1]")
    if not (len(residuals) == len(tile_to_output) == len(valid_masks)):
        raise ValueError("residuals, transforms, and valid masks must have equal length")
    parents = [int(value) for value in torch.as_tensor(parent_frame_id).reshape(-1).tolist()]
    parent_count = len(output_hws) if not isinstance(output_hws, Mapping) else (max(output_hws, default=-1) + 1)
    blend_device = residuals[0].device if residuals else torch.device("cpu")
    merged = [torch.zeros(_resolve_output_hw(output_hws, index), dtype=torch.float32, device=blend_device) for index in range(parent_count)]
    weights = [torch.zeros_like(value) for value in merged]

    for residual, transform, valid_mask, parent in zip(residuals, tile_to_output, valid_masks, parents):
        if parent < 0 or parent >= parent_count:
            raise ValueError(f"parent_frame_id out of range: {parent}")
        residual = residual.float()
        if residual.ndim != 2:
            raise ValueError("each residual must have shape (H, W)")
        valid_mask = valid_mask.to(device=residual.device, dtype=torch.float32)
        if valid_mask.shape != residual.shape:
            raise ValueError("residual and valid mask shapes must match")
        output_hw = _resolve_output_hw(output_hws, parent)
        output_to_tile = torch.linalg.inv(_as_float_tensor(transform, device=residual.device))
        finite_mask = torch.isfinite(residual).to(dtype=torch.float32)
        sampled_residual = sample_with_pixel_transform(torch.nan_to_num(residual), output_to_tile, output_hw)
        sampled_valid = sample_with_pixel_transform(valid_mask, output_to_tile, output_hw)
        sampled_finite = sample_with_pixel_transform(finite_mask, output_to_tile, output_hw)
        edge_weight = _edge_weights(residual.shape[0], residual.shape[1], min_weight, residual.device)
        sampled_weight = sample_with_pixel_transform(edge_weight, output_to_tile, output_hw)
        finite = torch.isfinite(sampled_residual) & torch.isfinite(sampled_weight)
        valid = (sampled_valid > 0.5) & (sampled_finite > 0.5) & finite
        sampled_weight = torch.where(valid, sampled_weight.clamp_min(min_weight), torch.zeros_like(sampled_weight))
        sampled_residual = torch.where(valid, sampled_residual, torch.zeros_like(sampled_residual))
        merged[parent] += sampled_residual * sampled_weight
        weights[parent] += sampled_weight

    result = []
    coverage = []
    for value, weight in zip(merged, weights):
        covered = weight > 0
        result.append(torch.where(covered, value / weight.clamp_min(min_weight), torch.zeros_like(value)))
        coverage.append(covered)
    return result, coverage
