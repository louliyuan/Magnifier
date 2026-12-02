"""Composite predicted tile depths on the source image grid."""
from __future__ import annotations

import math
import torch

from vggt_omega.highres.geometry import _edge_weights, sample_with_pixel_transform


@torch.inference_mode()
def fuse_tile_depths(depths, source_to_tile, valid_masks, parent_frame_id,
                     crop_boxes, source_sizes, *, chunk_rows=128):
    """Return full source-resolution depth and explicit coverage, without fallback."""
    count = len(depths)
    if not count or any(len(x) != count for x in (source_to_tile, valid_masks, parent_frame_id, crop_boxes)):
        raise ValueError('tile metadata lengths must agree and be nonempty')
    if not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError('chunk_rows must be positive')
    sizes = []
    for size in source_sizes:
        values = torch.as_tensor(size).tolist()
        if len(values) != 2 or any(not math.isfinite(v) or int(v) != v or v < 1 for v in values):
            raise ValueError('source sizes must be positive integral width,height')
        sizes.append(tuple(map(int, values)))
    prepared = [[] for _ in sizes]
    for depth, transform, mask, parent, box in zip(depths, source_to_tile, valid_masks, parent_frame_id, crop_boxes):
        if int(parent) != parent or not 0 <= int(parent) < len(sizes):
            raise ValueError('invalid parent frame id')
        parent = int(parent)
        depth = torch.as_tensor(depth)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        mask = torch.as_tensor(mask)
        if depth.ndim != 2 or min(depth.shape) < 1 or mask.shape != depth.shape or mask.dtype != torch.bool:
            raise ValueError('tile depth and bool mask must have matching H,W shapes')
        if depth.device.type != 'cpu' or mask.device.type != 'cpu':
            raise ValueError('offline fusion is CPU-only')
        if not torch.isfinite(depth[mask]).all() or (depth[mask] <= 0).any():
            raise ValueError('valid tile depth must be positive and finite')
        transform = torch.as_tensor(transform, dtype=torch.float32)
        if transform.device.type != 'cpu' or transform.shape != (3, 3) or not torch.isfinite(transform).all():
            raise ValueError('source_to_tile must be a finite CPU 3x3 matrix')
        if abs(float(torch.linalg.det(transform))) < 1e-12 or not torch.allclose(transform[2], torch.tensor([0., 0., 1.])):
            raise ValueError('source_to_tile must be an invertible affine transform')
        bounds = torch.as_tensor(box).tolist()
        if len(bounds) != 4 or not all(math.isfinite(v) for v in bounds):
            raise ValueError('invalid crop box')
        left, top, right, bottom = bounds
        width, height = sizes[parent]
        if not 0 <= left < right <= width or not 0 <= top < bottom <= height:
            raise ValueError('crop box outside source image')
        weight = _edge_weights(*depth.shape, 1e-3, depth.device) * mask
        numerator = torch.where(mask, depth.float(), torch.zeros_like(weight)) * weight
        prepared[parent].append((torch.stack((numerator, weight)), transform, bounds))
    outputs, coverages = [], []
    for (width, height), tiles in zip(sizes, prepared):
        output = torch.zeros(height, width)
        coverage = torch.zeros(height, width, dtype=torch.bool)
        for start in range(0, height, chunk_rows):
            stop = min(start + chunk_rows, height)
            accumulator = torch.zeros(2, stop - start, width)
            for weighted, transform, (left, top, right, bottom) in tiles:
                x0, x1 = max(0, math.ceil(left)), min(width, math.ceil(right))
                y0, y1 = max(start, math.ceil(top)), min(stop, math.ceil(bottom))
                if x0 >= x1 or y0 >= y1:
                    continue
                offset = torch.tensor([[1., 0., x0], [0., 1., y0], [0., 0., 1.]])
                sampled = sample_with_pixel_transform(weighted, transform @ offset, (y1 - y0, x1 - x0))
                accumulator[:, y0 - start:y1 - start, x0:x1] += sampled
            covered = accumulator[1] > 0
            output[start:stop] = torch.where(covered, accumulator[0] / accumulator[1].clamp_min(1e-30), 0.)
            coverage[start:stop] = covered
        outputs.append(output); coverages.append(coverage)
    return outputs, coverages

