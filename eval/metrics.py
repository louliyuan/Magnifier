from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def pad_extrinsics(extrinsics: np.ndarray) -> np.ndarray:
    values = np.asarray(extrinsics, dtype=np.float64)
    if values.ndim != 3 or values.shape[-1] != 4 or values.shape[-2] not in (3, 4):
        raise ValueError(f"expected (N,3,4) or (N,4,4), got {values.shape}")
    if values.shape[-2] == 4:
        return values.copy()
    output = np.zeros((values.shape[0], 4, 4), dtype=np.float64)
    output[:, :3] = values
    output[:, 3, 3] = 1.0
    return output


def _as_frames(
    values: np.ndarray | Sequence[np.ndarray], label: str
) -> list[np.ndarray]:
    if isinstance(values, np.ndarray):
        if values.ndim == 2:
            return [values]
        if values.ndim == 3:
            return [values[index] for index in range(values.shape[0])]
        raise ValueError(
            f"{label} must have shape [H,W] or [N,H,W], got {values.shape}"
        )
    frames = [np.asarray(frame) for frame in values]
    if not frames or any(frame.ndim != 2 for frame in frames):
        raise ValueError(f"{label} must contain one or more [H,W] arrays")
    return frames


def _align_depth(
    prediction: np.ndarray, target: np.ndarray, mask: np.ndarray, alignment: str
) -> np.ndarray:
    if alignment == "none":
        return prediction
    source = prediction[mask]
    destination = target[mask]
    if alignment == "scale":
        valid = np.abs(source) > 1e-12
        if not np.any(valid):
            raise ValueError("cannot scale-align an all-zero depth prediction")
        scale = float(np.median(destination[valid] / source[valid]))
        return prediction * scale
    if alignment == "affine":
        # Robust median scale-and-shift estimator for scale-free depth evaluation.
        source_centered = source - np.median(source) + 1e-8
        destination_centered = destination - np.median(destination) + 1e-8
        valid = np.abs(source_centered) > 1e-12
        if not np.any(valid):
            raise ValueError("cannot affine-align a constant depth prediction")
        scale = float(np.median(destination_centered[valid] / source_centered[valid]))
        shift = float(np.median(destination - scale * source))
        return prediction * scale + shift
    raise ValueError(f"unknown depth alignment: {alignment}")


def depth_metrics(
    predicted: np.ndarray | Sequence[np.ndarray],
    target: np.ndarray | Sequence[np.ndarray],
    *,
    masks: np.ndarray | Sequence[np.ndarray] | None = None,
    alignment: str = "affine",
    min_depth: float = 0.1,
    max_depth: float | None = 100.0,
    min_valid_pixels: int = 10,
) -> dict[str, float | int]:
    if min_valid_pixels <= 0:
        raise ValueError("min_valid_pixels must be positive")
    predictions = _as_frames(predicted, "predicted depth")
    targets = _as_frames(target, "target depth")
    if len(predictions) != len(targets):
        raise ValueError(
            f"depth frame count mismatch: {len(predictions)} vs {len(targets)}"
        )
    mask_frames = None if masks is None else _as_frames(masks, "depth mask")
    if mask_frames is not None and len(mask_frames) != len(predictions):
        raise ValueError("depth mask frame count mismatch")

    rows: list[tuple[float, float, float]] = []
    valid_pixels = 0
    for index, (prediction, ground_truth) in enumerate(zip(predictions, targets)):
        if prediction.shape != ground_truth.shape:
            raise ValueError(
                f"depth shape mismatch in frame {index}: {prediction.shape} vs {ground_truth.shape}"
            )
        prediction = np.asarray(prediction, dtype=np.float64)
        ground_truth = np.asarray(ground_truth, dtype=np.float64)
        mask = (
            np.isfinite(prediction)
            & np.isfinite(ground_truth)
            & (ground_truth > min_depth)
        )
        if max_depth is not None:
            mask &= ground_truth < max_depth
        if mask_frames is not None:
            frame_mask = np.asarray(mask_frames[index], dtype=bool)
            if frame_mask.shape != prediction.shape:
                raise ValueError(f"depth mask shape mismatch in frame {index}")
            mask &= frame_mask
        if int(mask.sum()) < min_valid_pixels:
            continue

        upper = np.inf if max_depth is None else max_depth
        prediction = np.clip(prediction, min_depth, upper)
        ground_truth = np.clip(ground_truth, min_depth, upper)
        aligned = _align_depth(prediction, ground_truth, mask, alignment)
        estimate = np.clip(aligned[mask], 1e-12, None)
        reference = ground_truth[mask]
        abs_rel = float(np.mean(np.abs(estimate - reference) / reference))
        rmse = float(np.sqrt(np.mean((estimate - reference) ** 2)))
        ratio = np.maximum(estimate / reference, reference / estimate)
        rows.append((abs_rel, rmse, float(np.mean(ratio < 1.25))))
        valid_pixels += int(mask.sum())

    if not rows:
        raise ValueError("no valid depth frames")
    values = np.asarray(rows, dtype=np.float64)
    return {
        "AbsRel": float(values[:, 0].mean()),
        "RMSE": float(values[:, 1].mean()),
        "delta1": float(values[:, 2].mean()),
        "valid_frames": len(rows),
        "valid_pixels": valid_pixels,
    }


def _inverse_se3(matrix: np.ndarray) -> np.ndarray:
    output = np.repeat(np.eye(4, dtype=np.float64)[None], len(matrix), axis=0)
    rotation = matrix[:, :3, :3]
    translation = matrix[:, :3, 3]
    output[:, :3, :3] = np.swapaxes(rotation, 1, 2)
    output[:, :3, 3] = -np.einsum("nij,nj->ni", output[:, :3, :3], translation)
    return output


def pose_errors(predicted: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    predicted_pose = pad_extrinsics(predicted)
    target_pose = pad_extrinsics(target)
    if predicted_pose.shape != target_pose.shape:
        raise ValueError(
            f"pose shape mismatch: {predicted_pose.shape} vs {target_pose.shape}"
        )
    if len(target_pose) < 2:
        raise ValueError("pose evaluation requires at least two views")

    first, second = np.triu_indices(len(target_pose), k=1)
    relative_target = target_pose[second] @ _inverse_se3(target_pose[first])
    relative_predicted = predicted_pose[second] @ _inverse_se3(predicted_pose[first])

    relative_rotation = (
        relative_predicted[:, :3, :3] @ np.swapaxes(relative_target[:, :3, :3], 1, 2)
    )
    cosine = np.clip(
        (np.trace(relative_rotation, axis1=1, axis2=2) - 1.0) / 2.0,
        -1.0,
        1.0,
    )
    rotation = np.degrees(np.arccos(cosine))

    target_translation = relative_target[:, :3, 3]
    predicted_translation = relative_predicted[:, :3, 3]
    target_norm = np.linalg.norm(target_translation, axis=1)
    predicted_norm = np.linalg.norm(predicted_translation, axis=1)
    valid = (target_norm > 1e-15) & (predicted_norm > 1e-15)
    translation = np.full(len(first), 90.0, dtype=np.float64)
    if np.any(valid):
        cosine = np.sum(
            target_translation[valid] * predicted_translation[valid], axis=1
        ) / (target_norm[valid] * predicted_norm[valid])
        # Relative translation is sign-ambiguous for the standard pose AUC.
        cosine = np.clip(np.abs(cosine), 0.0, 1.0)
        cosine[np.isclose(cosine, 1.0, rtol=0.0, atol=1e-12)] = 1.0
        translation[valid] = np.degrees(np.arccos(cosine))
    return rotation, translation


def _histogram_auc(errors: np.ndarray, threshold: int) -> float:
    if threshold <= 0:
        raise ValueError("AUC threshold must be positive")
    histogram, _ = np.histogram(errors, bins=np.arange(threshold + 1))
    return float(np.mean(np.cumsum(histogram.astype(float) / len(errors))) * 100.0)


def pose_metrics(rotation: np.ndarray, translation: np.ndarray) -> dict[str, float]:
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64)
    if rotation.shape != translation.shape or rotation.ndim != 1 or not rotation.size:
        raise ValueError("pose arrays must be non-empty 1D arrays with matching shapes")
    errors = np.maximum(rotation, translation)
    if not np.all(np.isfinite(errors)):
        raise ValueError("pose errors must be finite")
    return {
        "AUC@3": _histogram_auc(errors, 3),
        "AUC@30": _histogram_auc(errors, 30),
    }


def _flatten_points(
    points: np.ndarray, mask: np.ndarray | None, label: str
) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    if values.ndim < 2 or values.shape[-1] != 3:
        raise ValueError(f"{label} must end in XYZ coordinates, got {values.shape}")
    spatial_shape = values.shape[:-1]
    valid = np.all(np.isfinite(values), axis=-1)
    if mask is not None:
        provided = np.asarray(mask, dtype=bool)
        if provided.shape != spatial_shape:
            raise ValueError(
                f"{label} mask shape mismatch: {provided.shape} vs {spatial_shape}"
            )
        valid &= provided
    output = values[valid]
    if not len(output):
        raise ValueError(f"{label} has no valid points")
    return output


def _paired_sim3(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    if source.shape != target.shape or len(source) < 3:
        raise ValueError("paired_sim3 requires at least three corresponding point pairs")
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = target_centered.T @ source_centered / len(source)
    u, singular, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1.0
    rotation = u @ correction @ vt
    variance = float(np.mean(np.sum(source_centered**2, axis=1)))
    if variance <= 1e-15:
        raise ValueError("cannot estimate Sim(3) from coincident points")
    scale = float(np.sum(singular * np.diag(correction)) / variance)
    translation = target_mean - scale * (rotation @ source_mean)
    return scale * (source @ rotation.T) + translation


def _mean_nearest_distance(
    source: np.ndarray, target: np.ndarray, chunk_size: int
) -> float:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    try:
        from scipy.spatial import cKDTree  # type: ignore[import-not-found]

        distances, _ = cKDTree(target).query(source, k=1, workers=1)
        return float(np.mean(distances))
    except ImportError:
        pass
    total = 0.0
    count = 0
    for start in range(0, len(source), chunk_size):
        chunk = source[start : start + chunk_size]
        squared = np.sum((chunk[:, None, :] - target[None, :, :]) ** 2, axis=-1)
        distances = np.sqrt(np.min(squared, axis=1))
        total += float(distances.sum())
        count += len(distances)
    return total / count


def pointmap_metrics(
    predicted: np.ndarray,
    target: np.ndarray,
    *,
    prediction_mask: np.ndarray | None = None,
    target_mask: np.ndarray | None = None,
    alignment: str = "none",
    chunk_size: int = 2048,
) -> dict[str, float | int]:
    prediction_points = _flatten_points(predicted, prediction_mask, "prediction")
    target_points = _flatten_points(target, target_mask, "target")
    if alignment == "paired_sim3":
        prediction_points = _paired_sim3(prediction_points, target_points)
    elif alignment != "none":
        raise ValueError(f"unknown point-map alignment: {alignment}")
    return {
        "Acc": _mean_nearest_distance(prediction_points, target_points, chunk_size),
        "Comp": _mean_nearest_distance(target_points, prediction_points, chunk_size),
        "prediction_points": len(prediction_points),
        "target_points": len(target_points),
    }
