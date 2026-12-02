"""Run two-stage Magnifier inference and export original-grid geometry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from vggt_omega.highres.fusion import fuse_tile_depths
from vggt_omega.highres.tiling import View, plan_tiles, prepare_views
from vggt_omega.utils.load_fn import _load_rgb_image
from vggt_omega.utils.pose_enc import encoding_to_camera

MAX_INPUT_PIXELS = 450_000_000


def _source_sizes(paths):
    sizes = []
    for path in paths:
        with Image.open(path) as image:
            if image.width * image.height > MAX_INPUT_PIXELS:
                raise ValueError(f"image exceeds {MAX_INPUT_PIXELS} pixels: {path}")
            if image.getexif().get(274, 1) != 1:
                raise ValueError(f"normalize EXIF orientation before inference: {path}")
            sizes.append(image.size)
    return sizes


def _point_samples(depth, intrinsic, extrinsic, stride):
    """Unproject valid sampled optical-axis depths using OpenCV W2C cameras."""
    sampled = depth[::stride, ::stride]
    v, u = np.nonzero(np.isfinite(sampled) & (sampled > 0))
    v, u = v * stride, u * stride
    pixels = np.stack((u, v, np.ones_like(u)), axis=-1)
    rays = pixels @ np.linalg.inv(intrinsic).T
    camera = rays * depth[v, u, None]
    world = (camera - extrinsic[:, 3]) @ extrinsic[:, :3]
    return world.astype(np.float32), v, u


def _write_rgb_ply(path, blocks):
    dtype = np.dtype([(k, "<f4") for k in "xyz"] + [(k, "u1") for k in ("red", "green", "blue")])
    count = sum(len(points) for points, _ in blocks)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    with path.open("xb") as handle:
        handle.write(header.encode("ascii"))
        for points, colors in blocks:
            if points.shape != colors.shape or not np.isfinite(points).all():
                raise ValueError("invalid point or color block")
            rows = np.empty(len(points), dtype=dtype)
            for key, column in zip(dtype.names, (*points.T, *colors.T), strict=True):
                rows[key] = column
            rows.tofile(handle)


@torch.inference_mode()
def reconstruct(
    model,
    images,
    output_dir,
    *,
    device,
    global_resolution=512,
    tile_resolution=512,
    overlap=0.25,
    max_source_to_model_scale=8.0,
    max_tiles_per_frame=64,
    export_ply=False,
    save_points=False,
    point_stride=8,
):
    """Run one joint forward; then composite and export one full-resolution view at a time."""
    paths = [Path(path) for path in images]
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    if not paths or global_resolution <= 0 or global_resolution % 16 or point_stride < 1:
        raise ValueError("need images, a positive patch-aligned global resolution, and a positive point stride")

    sizes = _source_sizes(paths)
    specs = plan_tiles(
        sizes, image_resolution=tile_resolution, overlap=overlap,
        max_source_to_model_scale=max_source_to_model_scale, max_tiles_per_frame=max_tiles_per_frame,
    )
    global_images, global_meta = prepare_views(
        [View(str(path), parent) for parent, path in enumerate(paths)], global_resolution, "balanced"
    )
    tile_meta = []
    for parent, path in enumerate(paths):
        views = [
            View(str(path), parent, tile_idx=tile.tile_id, tile_box=tile.crop_box)
            for tile in specs if tile.parent_frame_id == parent
        ]
        _, prepared = prepare_views(views, tile_resolution, "balanced")
        tile_meta.extend(prepared)
    parents = [item.parent_frame_id for item in tile_meta]
    transform_global = [item.transform for item in global_meta]
    transforms_tile = [item.transform for item in tile_meta]
    prediction = model(
        global_images[None].to(device), [item.tensor.to(device) for item in tile_meta], parents,
        transform_global, transforms_tile, [item.crop_box for item in tile_meta], sizes,
    )
    w2c, model_k = encoding_to_camera(prediction["pose_enc"].float().cpu(), global_images.shape[-2:])
    w2c = w2c[0].numpy()
    # Geometry and RGB use the same pixel-center convention as prepare_views.
    source_k = np.linalg.inv(np.stack(transform_global)) @ model_k[0].numpy()
    if (not np.isfinite(w2c).all() or not np.isfinite(source_k).all()
            or np.any(source_k[:, (0, 1), (0, 1)] <= 0)):
        raise ValueError("invalid predicted camera intrinsics or extrinsics")
    tile_depth = [tile.detach().float().cpu() for tile in prediction["tile_depth"]]
    if len(tile_depth) != len(tile_meta):
        raise ValueError("expected one depth map per tile")
    del prediction

    output_dir.mkdir(parents=True, exist_ok=False)
    np.save(output_dir / "extrinsics_w2c.npy", w2c, allow_pickle=False)
    np.save(output_dir / "intrinsics.npy", source_k, allow_pickle=False)
    frame_metadata, point_blocks = [], []
    for index, (path, size) in enumerate(zip(paths, sizes, strict=True)):
        indices = [p for p, parent in enumerate(parents) if parent == index]
        fused, coverage = fuse_tile_depths(
            [tile_depth[p] for p in indices], [transforms_tile[p] for p in indices],
            [tile_meta[p].valid_mask for p in indices], [0] * len(indices),
            [tile_meta[p].crop_box for p in indices], [size],
        )
        depth = fused[0].numpy()
        name = f"depth_{index:04d}.npy"
        np.save(output_dir / name, depth, allow_pickle=False)
        frame_metadata.append({
            "image": path.name, "depth": name, "width": size[0], "height": size[1],
            "tiles": len(indices), "covered_fraction": float(coverage[0].sum()) / depth.size,
        })
        if export_ply or save_points:
            xyz, v, u = _point_samples(depth, source_k[index], w2c[index], point_stride)
            if export_ply:
                with _load_rgb_image(path) as image:
                    rgb = np.asarray(image)[v, u]
            else:
                rgb = None
            point_blocks.append((xyz, rgb))

    if export_ply:
        _write_rgb_ply(output_dir / "point_cloud.ply", point_blocks)
    if save_points:
        np.save(output_dir / "points.npy", np.concatenate([points for points, _ in point_blocks]), allow_pickle=False)
    (output_dir / "prediction.json").write_text(
        json.dumps({
            "frames": frame_metadata, "extrinsics_w2c": "extrinsics_w2c.npy", "intrinsics": "intrinsics.npy",
            "depth_semantics": "camera_z", "invalid_depth": 0, "units": "model",
            "point_stride": point_stride if point_blocks else None,
            "point_map": "points.npy" if save_points else None,
        }, indent=2) + "\n", encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="+", required=True, type=Path, help="Ordered RGB input views.")
    parser.add_argument("--base-checkpoint", required=True, type=Path)
    parser.add_argument("--adapter-checkpoint", required=True, type=Path)
    parser.add_argument("--camera-checkpoint", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--global-resolution", type=int, default=512)
    parser.add_argument("--tile-resolution", type=int, default=512)
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument("--max-source-to-model-scale", type=float, default=8.0)
    parser.add_argument("--max-tiles-per-frame", type=int, default=64)
    parser.add_argument("--export-ply", action="store_true")
    parser.add_argument("--save-points", action="store_true", help="Also export sampled XYZ as a NumPy array.")
    parser.add_argument("--point-stride", type=int, default=8)
    args = parser.parse_args()

    from vggt_omega.release import load_model

    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    _, model = load_model(args.base_checkpoint, args.adapter_checkpoint, args.camera_checkpoint, args.device)
    old_limit = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = MAX_INPUT_PIXELS
        reconstruct(
            model, args.images, args.output_dir, device=args.device, global_resolution=args.global_resolution,
            tile_resolution=args.tile_resolution, overlap=args.overlap,
            max_source_to_model_scale=args.max_source_to_model_scale, max_tiles_per_frame=args.max_tiles_per_frame,
            export_ply=args.export_ply, save_points=args.save_points, point_stride=args.point_stride,
        )
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit


if __name__ == "__main__":
    main()
