
import numpy as np
from PIL import Image
import pytest
import torch

from scripts.infer import reconstruct
from vggt_omega.highres.fusion import fuse_tile_depths


def test_fusion_blends_only_covered_area():
    transform = torch.eye(3)
    mask = torch.ones(4, 4, dtype=torch.bool)
    depth, cover = fuse_tile_depths(
        [torch.full((4, 4), 2.0), torch.full((4, 4), 4.0)],
        [transform, transform], [mask, mask], [0, 0],
        [(0, 0, 4, 4), (0, 0, 4, 4)], [(5, 4)], chunk_rows=2,
    )
    torch.testing.assert_close(depth[0][:, :4], torch.full((4, 4), 3.0))
    assert cover[0][:, :4].all() and not cover[0][:, 4].any()
    assert (depth[0][:, 4] == 0).all()


def test_full_resolution_geometry_and_exports(tmp_path):
    a, b = [tmp_path / f"{i}.png" for i in range(2)]
    for f, wh in [(a, (24, 16)), (b, (20, 20))]:
        Image.new("RGB", wh, (10, 20, 30)).save(f)

    class Stub:
        def __call__(self, images, tiles, parents, *_):
            assert images.shape[:2] == (1, 2) and len(tiles) == len(parents)
            return {
                "pose_enc": torch.tensor([[
                    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                ]]),
                "tile_depth": [torch.full((*tile.shape[-2:], 1), 2.0) for tile in tiles],
            }

    output = tmp_path / "out"
    reconstruct(Stub(), [a, b], output, device="cpu", global_resolution=32,
                tile_resolution=32, export_ply=True, save_points=True, point_stride=8)
    for i, shape in enumerate([(16, 24), (20, 20)]):
        dep = np.load(output / f"depth_{i:04d}.npy")
        assert dep.shape == shape
        np.testing.assert_allclose(dep, 2, atol=2e-6)
    w2c = np.load(output / "extrinsics_w2c.npy")
    k = np.load(output / "intrinsics.npy")
    pts = np.load(output / "points.npy")
    np.testing.assert_allclose(pts[0], np.linalg.solve(k[0], [0, 0, 1]) * 2 - w2c[0, :, 3], atol=1e-6)
    assert w2c.shape == (2, 3, 4) and k.shape == (2, 3, 3) and pts.shape == (15, 3)
    header, xyzrgb = (output / "point_cloud.ply").read_bytes().split(b"end_header\n")
    assert b"element vertex 15" in header and len(xyzrgb) == 15 * 15
    with pytest.raises(FileExistsError):
        reconstruct(Stub(), [a, b], output, device="cpu")
