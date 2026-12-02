import json

import pytest
import torch

from training.data.manifest import Stage1ManifestDataset, validate_record
from training.data.native_tile_depth import select_training_tiles


def make_record():
    height = width = 10
    tile_height = tile_width = 10
    batch = {
        "images": torch.ones(1, 2, 3, height, width),
        "depths": torch.ones(1, 2, height, width),
        "point_masks": torch.ones(1, 2, height, width, dtype=torch.bool),
        "world_points": torch.ones(1, 2, height, width, 3),
        "intrinsics": torch.eye(3).reshape(1, 1, 3, 3).repeat(1, 2, 1, 1),
        "extrinsics": torch.eye(3, 4).reshape(1, 1, 3, 4).repeat(1, 2, 1, 1),
        "depth_train_mask": torch.ones(1, dtype=torch.bool),
        "valid_seq_mask": torch.ones(1, dtype=torch.bool),
        "is_synthetic": torch.zeros(1, dtype=torch.bool),
    }
    sample = {
        "tile_images": torch.ones(2, 3, tile_height, tile_width),
        "parent_frame_id": torch.tensor([0, 1], dtype=torch.long),
        "source_to_global": torch.eye(3).repeat(2, 1, 1),
        "source_to_tile": torch.eye(3).repeat(2, 1, 1),
        "crop_boxes": torch.tensor([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=torch.float32),
        "source_sizes": torch.tensor([[10, 10], [10, 10]], dtype=torch.float32),
        "tile_depth": torch.ones(2, tile_height, tile_width),
        "tile_valid_mask": torch.ones(2, tile_height, tile_width, dtype=torch.bool),
    }
    return {"batch": batch, "sample": sample}


def test_manifest_loads_relative_tensor_records(tmp_path):
    samples = tmp_path / "samples"
    samples.mkdir()
    torch.save(make_record(), samples / "000.pt")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"version": 1, "samples": [{"id": "example", "path": "samples/000.pt"}]}))
    dataset = Stage1ManifestDataset(manifest)
    assert len(dataset) == 1
    assert dataset[0]["batch"]["images"].shape == (1, 2, 3, 10, 10)


def test_manifest_rejects_escape_and_bad_shape(tmp_path):
    outside = tmp_path.parent / "outside.pt"
    torch.save(make_record(), outside)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"version": 1, "samples": [{"id": "bad", "path": "../outside.pt"}]}))
    with pytest.raises(ValueError, match="outside"):
        Stage1ManifestDataset(manifest)
    bad = make_record()
    bad["sample"]["parent_frame_id"] = torch.tensor([0, 2])
    with pytest.raises(ValueError, match="parent_frame_id"):
        validate_record(bad)


def test_tile_selection_is_per_parent_and_deterministic():
    masks = torch.zeros(4, 12, 12, dtype=torch.bool)
    masks[0, :10] = True
    masks[1, :11] = True
    masks[2, :10] = True
    masks[3, :12] = True
    assert select_training_tiles(masks, torch.tensor([0, 0, 1, 1]), 2) == [1, 3]


def test_prepare_cli_builds_archive_shaped_record(tmp_path):
    import numpy as np
    from PIL import Image
    from training.data.prepare import prepare_record

    images, depths, masks, intrinsics, extrinsics = [], [], [], [], []
    for index in range(2):
        image = tmp_path / f"view{index}.png"
        Image.fromarray(np.full((32, 32, 3), 64 + index, dtype=np.uint8)).save(image)
        depth = tmp_path / f"depth{index}.npy"
        mask = tmp_path / f"mask{index}.npy"
        intrinsic = tmp_path / f"K{index}.npy"
        extrinsic = tmp_path / f"E{index}.npy"
        np.save(depth, np.ones((32, 32), dtype=np.float32))
        np.save(mask, np.ones((32, 32), dtype=bool))
        np.save(intrinsic, np.array([[24.0, 0, 16.0], [0, 24.0, 16.0], [0, 0, 1.0]]))
        matrix = np.eye(3, 4)
        matrix[0, 3] = index * 0.1
        np.save(extrinsic, matrix)
        images.append(image); depths.append(depth); masks.append(mask)
        intrinsics.append(intrinsic); extrinsics.append(extrinsic)
    record = prepare_record(images, depths, masks, intrinsics, extrinsics, resolution=32)
    assert record["batch"]["images"].shape == (1, 2, 3, 32, 32)
    assert record["sample"]["tile_images"].shape == (8, 3, 32, 32)
    assert record["sample"]["parent_frame_id"].tolist() == [0] * 4 + [1] * 4
