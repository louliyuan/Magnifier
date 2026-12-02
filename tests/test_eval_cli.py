from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from eval.evaluate import evaluate_manifest
from eval.io import load_array


def _write_fixture(root: Path) -> Path:
    target_depth = np.linspace(1.0, 2.0, 16, dtype=np.float32).reshape(4, 4)
    second_depth = np.linspace(2.0, 3.0, 12, dtype=np.float32).reshape(3, 4)
    np.save(root / "depth_pred_0.npy", target_depth)
    np.save(root / "depth_gt_0.npy", target_depth)
    np.save(root / "depth_pred_1.npy", second_depth)
    np.save(root / "depth_gt_1.npy", second_depth)

    poses = np.repeat(np.eye(4, dtype=np.float64)[None], 3, axis=0)
    poses[1, 0, 3] = 1.0
    poses[2, 1, 3] = 1.0
    np.save(root / "poses_pred.npy", poses)
    np.save(root / "poses_gt.npy", poses)

    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    np.save(root / "points_pred.npy", points)
    np.save(root / "points_gt.npy", points)

    manifest = {
        "schema_version": 1,
        "dataset": "tiny",
        "scenes": [
            {
                "name": "scene-1",
                "depth": {
                    "prediction": ["depth_pred_0.npy", "depth_pred_1.npy"],
                    "target": ["depth_gt_0.npy", "depth_gt_1.npy"],
                    "alignment": "none",
                    "min_depth": 0.0,
                },
                "pose": {
                    "prediction": "poses_pred.npy",
                    "target": "poses_gt.npy",
                    "convention": "world_to_camera",
                },
                "pointmap": {
                    "prediction": "points_pred.npy",
                    "target": "points_gt.npy",
                    "alignment": "none",
                },
            }
        ],
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def test_manifest_evaluation_reports_all_supported_tasks(tmp_path: Path) -> None:
    manifest = _write_fixture(tmp_path)

    report = evaluate_manifest(manifest)

    assert report["dataset"] == "tiny"
    assert report["metrics"]["depth"]["RMSE"] == 0.0
    assert report["metrics"]["pose"]["AUC@30"] == 100.0
    assert report["metrics"]["pointmap"]["Acc"] == 0.0
    assert report["protocol"]["pose_error"] == "max(rotation, translation-direction)"


def test_module_cli_writes_json_report(tmp_path: Path) -> None:
    manifest = _write_fixture(tmp_path)
    output = tmp_path / "report.json"

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "eval.evaluate",
            "--manifest",
            str(manifest),
            "--tasks",
            "depth",
            "pose",
            "pointmap",
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    report = json.loads(output.read_text())
    assert report["metrics"]["depth"]["delta1"] == 1.0
    assert '"AUC@3": 100.0' in completed.stdout


def test_array_loader_rejects_paths_outside_manifest_directory(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside.npy"
    np.save(outside, np.ones(1, dtype=np.float32))

    with pytest.raises(ValueError, match="outside manifest directory"):
        load_array(tmp_path, "../outside.npy")


def test_explicitly_requested_missing_task_is_an_error(tmp_path: Path) -> None:
    manifest = _write_fixture(tmp_path)
    value = json.loads(manifest.read_text())
    del value["scenes"][0]["pointmap"]
    manifest.write_text(json.dumps(value))

    with pytest.raises(ValueError, match="pointmap"):
        evaluate_manifest(manifest, ["pointmap"])
