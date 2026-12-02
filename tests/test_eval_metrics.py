from __future__ import annotations

import numpy as np

from eval.metrics import depth_metrics, pointmap_metrics, pose_errors, pose_metrics


def test_affine_depth_alignment_recovers_scale_and_shift() -> None:
    target = np.linspace(1.0, 4.0, 16, dtype=np.float64).reshape(1, 4, 4)
    prediction = (target - 0.5) / 2.0

    metrics = depth_metrics(
        prediction,
        target,
        alignment="affine",
        min_depth=0.0,
        max_depth=None,
    )

    assert metrics["AbsRel"] < 1e-12
    assert metrics["RMSE"] < 1e-12
    assert metrics["delta1"] == 1.0
    assert metrics["valid_frames"] == 1


def test_identical_world_to_camera_poses_have_perfect_auc() -> None:
    poses = np.repeat(np.eye(4, dtype=np.float64)[None], 3, axis=0)
    poses[1, 0, 3] = 1.0
    poses[2, 1, 3] = 1.0

    rotation, translation = pose_errors(poses, poses)
    metrics = pose_metrics(rotation, translation)

    np.testing.assert_allclose(rotation, 0.0, atol=1e-6)
    np.testing.assert_allclose(translation, 0.0, atol=1e-6)
    assert metrics == {"AUC@3": 100.0, "AUC@30": 100.0}


def test_paired_sim3_point_alignment_removes_known_similarity() -> None:
    target = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    rotation = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    prediction = 2.5 * (target @ rotation.T) + np.array([3.0, -2.0, 5.0])

    metrics = pointmap_metrics(prediction, target, alignment="paired_sim3")

    assert metrics["Acc"] < 1e-10
    assert metrics["Comp"] < 1e-10
    assert metrics["prediction_points"] == 4
    assert metrics["target_points"] == 4
