from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .io import load_array, load_frames
from .metrics import depth_metrics, pointmap_metrics, pose_errors, pose_metrics


TASKS = ("depth", "pose", "pointmap")


def _mean_metrics(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, float]:
    return {key: float(np.mean([float(row[key]) for row in rows])) for key in keys}


def _read_manifest(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if value.get("schema_version") != 1:
        raise ValueError("manifest schema_version must be 1")
    if not isinstance(value.get("dataset"), str) or not value["dataset"]:
        raise ValueError("manifest dataset must be a non-empty string")
    scenes = value.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("manifest scenes must be a non-empty list")
    names = [scene.get("name") for scene in scenes if isinstance(scene, dict)]
    invalid_names = any(not isinstance(name, str) or not name for name in names)
    if len(names) != len(scenes) or invalid_names:
        raise ValueError("every scene must have a non-empty name")
    if len(set(names)) != len(names):
        raise ValueError("scene names must be unique")
    return value


def _evaluate_depth(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    prediction = load_frames(root, config["prediction"], label="depth prediction")
    target = load_frames(root, config["target"], label="depth target")
    masks = None
    if "mask" in config:
        masks = load_frames(root, config["mask"], label="depth mask")
    max_depth = config.get("max_depth", 100.0)
    row = depth_metrics(
        prediction,
        target,
        masks=masks,
        alignment=config.get("alignment", "affine"),
        min_depth=float(config.get("min_depth", 0.1)),
        max_depth=None if max_depth is None else float(max_depth),
        min_valid_pixels=int(config.get("min_valid_pixels", 10)),
    )
    return {
        **row,
        "alignment": config.get("alignment", "affine"),
        "min_depth": float(config.get("min_depth", 0.1)),
        "max_depth": max_depth,
        "min_valid_pixels": int(config.get("min_valid_pixels", 10)),
    }


def _evaluate_pose(
    root: Path, config: dict[str, Any]
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    convention = config.get("convention", "world_to_camera")
    if convention != "world_to_camera":
        raise ValueError("pose convention must be 'world_to_camera'")
    prediction = load_array(root, config["prediction"])
    target = load_array(root, config["target"])
    rotation, translation = pose_errors(prediction, target)
    row: dict[str, Any] = {
        **pose_metrics(rotation, translation),
        "convention": convention,
        "pairs": int(len(rotation)),
        "rotation_mean_degrees": float(rotation.mean()),
        "translation_direction_mean_degrees": float(translation.mean()),
    }
    return row, rotation, translation


def _evaluate_pointmap(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    prediction_mask = target_mask = None
    if "mask" in config:
        prediction_mask = target_mask = load_array(root, config["mask"])
    if "prediction_mask" in config:
        prediction_mask = load_array(root, config["prediction_mask"])
    if "target_mask" in config:
        target_mask = load_array(root, config["target_mask"])
    alignment = config.get("alignment", "none")
    row = pointmap_metrics(
        load_array(root, config["prediction"]),
        load_array(root, config["target"]),
        prediction_mask=prediction_mask,
        target_mask=target_mask,
        alignment=alignment,
        chunk_size=int(config.get("chunk_size", 2048)),
    )
    return {**row, "alignment": alignment}


def evaluate_manifest(
    manifest_path: str | Path, tasks: list[str] | tuple[str, ...] | None = None
) -> dict[str, Any]:
    path = Path(manifest_path).expanduser().resolve()
    manifest = _read_manifest(path)
    root = path.parent
    requested = set(TASKS if tasks is None else tasks)
    unknown = requested - set(TASKS)
    if unknown:
        raise ValueError(f"unknown tasks: {sorted(unknown)}")
    if tasks is not None:
        missing = {
            task
            for task in requested
            if not any(task in scene for scene in manifest["scenes"])
        }
        if missing:
            raise ValueError(f"requested tasks are absent from the manifest: {sorted(missing)}")

    per_scene: dict[str, dict[str, Any]] = {}
    depth_rows: list[dict[str, Any]] = []
    point_rows: list[dict[str, Any]] = []
    rotations: list[np.ndarray] = []
    translations: list[np.ndarray] = []
    for scene in manifest["scenes"]:
        scene_result: dict[str, Any] = {}
        for task in TASKS:
            if task not in requested or task not in scene:
                continue
            if task == "depth":
                row = _evaluate_depth(root, scene[task])
                depth_rows.append(row)
            elif task == "pose":
                row, rotation, translation = _evaluate_pose(root, scene[task])
                rotations.append(rotation)
                translations.append(translation)
            else:
                row = _evaluate_pointmap(root, scene[task])
                point_rows.append(row)
            scene_result[task] = row
        if scene_result:
            per_scene[scene["name"]] = scene_result

    metrics: dict[str, Any] = {}
    if depth_rows:
        metrics["depth"] = {
            **_mean_metrics(depth_rows, ("AbsRel", "RMSE", "delta1")),
            "valid_frames": int(sum(row["valid_frames"] for row in depth_rows)),
            "valid_pixels": int(sum(row["valid_pixels"] for row in depth_rows)),
        }
    if rotations:
        rotation = np.concatenate(rotations)
        translation = np.concatenate(translations)
        metrics["pose"] = {
            **pose_metrics(rotation, translation),
            "pairs": int(len(rotation)),
        }
    if point_rows:
        metrics["pointmap"] = _mean_metrics(point_rows, ("Acc", "Comp"))
    if not metrics:
        raise ValueError("none of the requested tasks are present in the manifest")

    return {
        "schema_version": 1,
        "dataset": manifest["dataset"],
        "metrics": metrics,
        "per_scene": per_scene,
        "protocol": {
            "aggregation": "macro mean across scenes; pose AUC pools all within-scene pairs",
            "depth": (
                "AbsRel, per-frame RMSE, delta1; alignment and valid range "
                "come from each scene"
            ),
            "pose_convention": "world_to_camera",
            "pose_error": "max(rotation, translation-direction)",
            "pose_auc": "1-degree histogram AUC at 3 and 30 degrees",
            "pointmap": (
                "mean nearest-neighbor accuracy (prediction-to-GT) and "
                "completeness (GT-to-prediction)"
            ),
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate offline Magnifier predictions.")
    parser.add_argument("--manifest", required=True, help="Path to a schema-v1 JSON manifest.")
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=TASKS,
        help="Tasks to evaluate (default: all tasks present in the manifest).",
    )
    parser.add_argument("--output", help="Optional JSON report path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = evaluate_manifest(args.manifest, args.tasks)
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(encoded)
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
