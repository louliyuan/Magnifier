# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the LICENSE file in
# the root directory of this source tree.

"""Stage-2 CameraHead fine-tuning for Magnifier.

The attention backbone, Attention LoRA adapters, image encoder, and DenseHead
remain frozen. Only the original VGGT-Omega ``camera_head`` is optimized.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import torch


CHECKPOINT_FORMAT_VERSION = 1
CHECKPOINT_STAGE = "stage2_camera_head"


def camera_loss_recipe() -> dict[str, Any]:
    """Return the camera-only objective used for Stage-2 training."""
    return {
        "camera": {
            "weight": 5.0,
            "weight_trans": 2.0,
            "weight_rot": 1.0,
            "weight_focal": 1.0,
            "normalize_trans_by_gt_scale": True,
            "weight_pairwise": 1.0,
            "pairwise_weight_rotation": 1.0,
            "pairwise_weight_translation": 1.0,
        },
        "depth": None,
        "point": None,
        "track": None,
        "normalize_predictions": False,
        "normalize_gt": "global",
        "rel_to_first_cam": False,
        "intrinsics_warmup_ratio": 0.6,
    }


def configure_camera_head_training(model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    """Freeze the complete model and enable only its original CameraHead."""
    model.requires_grad_(False)
    model.eval()
    camera_head = getattr(model, "camera_head", None)
    if not isinstance(camera_head, torch.nn.Module):
        raise ValueError("the loaded model does not expose an original camera_head")
    camera_head.requires_grad_(True)
    camera_head.train()
    trainable = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if not trainable or any(not name.startswith("camera_head.") for name in trainable):
        raise RuntimeError("Stage 2 must train only parameters under camera_head")
    return trainable


def step_camera_head(
    loss: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    parameters: Iterable[torch.nn.Parameter],
    *,
    max_grad_norm: float,
) -> float:
    """Backpropagate one camera-only step and return the unclipped grad norm."""
    if loss.ndim != 0 or not torch.isfinite(loss):
        raise ValueError("camera objective must be a finite scalar")
    parameters = tuple(parameters)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in parameters):
        raise RuntimeError("CameraHead produced a missing or non-finite gradient")
    grad_norm = torch.nn.utils.clip_grad_norm_(
        parameters, max_grad_norm, error_if_nonfinite=True
    )
    if float(grad_norm) <= 0:
        raise RuntimeError("CameraHead gradient is zero")
    optimizer.step()
    return float(grad_norm)


def _camera_head_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu()
        for name, value in model.camera_head.state_dict().items()
    }


def save_training_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    data_step: int,
    config: Mapping[str, Any],
) -> None:
    """Save an atomic Stage-2 checkpoint.

    ``camera_head`` is intentionally a top-level state dict so
    ``vggt_omega.release.load_model(camera_checkpoint=...)`` can load the
    artifact without knowing about optimizer state.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "stage": CHECKPOINT_STAGE,
        "camera_head": _camera_head_state(model),
        "optimizer": optimizer.state_dict(),
        "completed_steps": int(step),
        "data_step": int(data_step),
        "config": dict(config),
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_training_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    expected_identity: Mapping[str, str] | None = None,
) -> tuple[int, int]:
    """Restore CameraHead and optimizer state from a Stage-2 checkpoint."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError("unsupported Stage-2 checkpoint format")
    if payload.get("stage") != CHECKPOINT_STAGE:
        raise ValueError("checkpoint is not a Stage-2 CameraHead checkpoint")
    if expected_identity is not None:
        config = payload.get("config", {})
        mismatched = [
            key for key, value in expected_identity.items() if config.get(key) != value
        ]
        if mismatched:
            raise ValueError(
                "resume checkpoint identity mismatch: " + ", ".join(sorted(mismatched))
            )
    model.camera_head.load_state_dict(payload["camera_head"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    parameter_device = next(model.camera_head.parameters()).device
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(parameter_device)
    torch.set_rng_state(payload["rng_cpu"])
    if payload.get("rng_cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["rng_cuda"])
    step = payload.get("completed_steps")
    data_step = payload.get("data_step")
    if not isinstance(step, int) or step < 0 or not isinstance(data_step, int) or data_step < 0:
        raise ValueError("invalid Stage-2 checkpoint progress")
    return step, data_step



def _move_batch(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def predict_camera(
    wrapper: torch.nn.Module,
    native: torch.nn.Module,
    batch: Mapping[str, Any],
    sample: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the paper feature path while skipping the frozen DenseHead decode."""
    required = (
        "tile_images",
        "parent_frame_id",
        "source_to_global",
        "source_to_tile",
        "crop_boxes",
        "source_sizes",
    )
    missing = [key for key in required if key not in sample]
    if missing:
        raise ValueError(f"sample is missing model inputs: {', '.join(missing)}")
    dense_head = getattr(native, "dense_head", None)
    native.dense_head = None
    try:
        output = wrapper._forward_impl(
            batch["images"],
            [tile.to(batch["images"].device) for tile in sample["tile_images"]],
            sample["parent_frame_id"].tolist(),
            sample["source_to_global"],
            sample["source_to_tile"],
            sample["crop_boxes"].tolist(),
            sample["source_sizes"].tolist(),
            decode_tiles=False,
        )
    finally:
        native.dense_head = dense_head
    if "pose_enc" not in output:
        raise RuntimeError("CameraHead did not return pose_enc")
    output["pose_enc_list"] = [output["pose_enc"]]
    return output


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.steps < 1 or args.checkpoint_every < 1 or args.max_grad_norm <= 0:
        raise ValueError("steps, checkpoint-every, and max-grad-norm must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    from training.data.manifest import Stage1ManifestDataset
    from training.losses.loss import MultitaskLoss
    from vggt_omega.release import load_model, sha256_file

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    native, wrapper = load_model(
        base_checkpoint=args.base_checkpoint,
        adapter_checkpoint=args.adapter_checkpoint,
        camera_checkpoint=None,
        device=device,
    )
    wrapper.eval()  # Never call wrapper.train(): Attention LoRA remains frozen.
    trainable = configure_camera_head_training(native)
    criterion = MultitaskLoss(**camera_loss_recipe()).to(device)
    optimizer = torch.optim.AdamW(
        trainable.values(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    dataset = Stage1ManifestDataset(args.manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "base_checkpoint": str(args.base_checkpoint),
        "adapter_checkpoint": str(args.adapter_checkpoint),
        "manifest": str(args.manifest),
        "base_identity": sha256_file(args.base_checkpoint),
        "adapter_identity": sha256_file(args.adapter_checkpoint),
        "steps": args.steps,
        "optimizer": {
            "name": "AdamW",
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
        },
        "max_grad_norm": args.max_grad_norm,
        "loss": camera_loss_recipe(),
        "trainable": sorted(trainable),
    }

    step = data_step = 0
    if args.resume is not None:
        step, data_step = load_training_checkpoint(
            args.resume,
            native,
            optimizer,
            expected_identity={
                "base_identity": config["base_identity"],
                "adapter_identity": config["adapter_identity"],
            },
        )
    log_path = args.output_dir / "train.jsonl"
    with log_path.open("a" if args.resume else "w") as log:
        while step < args.steps:
            index = data_step % len(dataset)
            record = dataset[index]
            batch, sample = record["batch"], record["sample"]
            sample_id = dataset.groups[index]["id"]
            batch = _move_batch(batch, device)
            predictions = predict_camera(wrapper, native, batch, sample)
            losses = criterion(
                predictions,
                batch,
                schedule_progress=min(step / args.steps, 1.0 - 1.0 / args.steps),
            )
            objective = losses.get("loss_objective")
            if not isinstance(objective, torch.Tensor):
                raise RuntimeError("camera loss did not return loss_objective")
            grad_norm = step_camera_head(
                objective,
                optimizer,
                trainable.values(),
                max_grad_norm=args.max_grad_norm,
            )
            step += 1
            data_step += 1
            row = {
                "step": step,
                "data_step": data_step,
                "sample_id": sample_id,
                "loss": float(objective.detach()),
                "grad_norm": grad_norm,
            }
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if step % args.checkpoint_every == 0 or step == args.steps:
                save_training_checkpoint(
                    args.output_dir / f"camera_head_step_{step:06d}.pt",
                    native,
                    optimizer,
                    step=step,
                    data_step=data_step,
                    config=config,
                )
            if step == 1 or step % 20 == 0:
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
