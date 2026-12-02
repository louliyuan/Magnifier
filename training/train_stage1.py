"""Stage 1: train only TWAA attention LoRA adapters.

The defaults use rank/alpha 8/8 (created by
``vggt_omega.release.load_model``), AdamW without weight decay, two
microbatches per update, a ten-update linear warmup to 1e-4, and the original
camera/depth/tile loss weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import torch

from training.data.manifest import Stage1ManifestDataset
from training.data.native_tile_depth import select_training_tiles
from training.losses import MultitaskLoss

DEFAULT_CHECKPOINTS = (200, 500, 1000, 1500, 2000)


def loss_recipe() -> dict:
    """Return the Stage-1 multitask loss configuration."""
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
        "depth": {
            "weight": 5.0,
            "weight_normal": 0.0,
            "min_valid_pts": 100,
            "abs_l1_loss_ratio": 1.0,
            "rel_l1_loss_ratio": 0.2,
            "max_pixel_loss": 100.0,
            "use_conf_loss": False,
            "add_separate_reg_loss": False,
            "separate_reg_loss_weight": 1.0,
            "gradient_loss_config": None,
            "apply_aux_loss_to_synthetic_only": False,
        },
        "point": None,
        "track": None,
        "normalize_predictions": False,
        "normalize_gt": "global",
        "rel_to_first_cam": False,
        "intrinsics_warmup_ratio": 0.6,
    }


def learning_rate(update: int) -> float:
    if not isinstance(update, int) or update < 0:
        raise ValueError("update must be a non-negative integer")
    return 1e-4 * min((update + 1) / 10, 1.0)


def schedule_progress(update: int) -> float:
    """Original intrinsics-warmup progress (saturates after update 199)."""
    if not isinstance(update, int) or update < 0:
        raise ValueError("update must be a non-negative integer")
    return min(update, 199) / 200


def configure_stage1_trainability(native: torch.nn.Module) -> list[tuple[str, torch.nn.Parameter]]:
    """Freeze the base model and expose only rank-8/alpha-8 attention LoRA tensors."""
    from vggt_omega.models.attention_lora import AttentionLoRA, validate_adapter_trainability

    native.requires_grad_(False)
    modules = [(name, module) for name, module in native.named_modules() if isinstance(module, AttentionLoRA)]
    if not modules:
        raise ValueError("the model loader did not inject attention LoRA modules")
    for _, module in modules:
        if module.rank != 8 or module.alpha != 8:
            raise ValueError("Stage 1 requires Attention LoRA rank=8 and alpha=8")
        module.A.requires_grad_(True)
        module.B.requires_grad_(True)
    validate_adapter_trainability(native)
    return [(name, parameter) for name, parameter in native.named_parameters() if parameter.requires_grad]


def _to_device(values: dict, device: torch.device) -> dict:
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in values.items()}


def _forward(wrapper: torch.nn.Module, batch: dict, sample: dict, device: torch.device) -> tuple[dict, list[int]]:
    selected = select_training_tiles(
        sample["tile_valid_mask"], sample["parent_frame_id"], batch["images"].shape[1]
    )
    predictions = wrapper(
        batch["images"],
        [tile.to(device) for tile in sample["tile_images"]],
        sample["parent_frame_id"].tolist(),
        sample["source_to_global"],
        sample["source_to_tile"],
        sample["crop_boxes"].tolist(),
        sample["source_sizes"].tolist(),
        tile_indices=selected,
    )
    predictions["tile_supervision"] = {
        "depth": sample["tile_depth"][selected].to(device),
        "mask": sample["tile_valid_mask"][selected].to(device),
    }
    predictions["pose_enc_list"] = [predictions["pose_enc"]]
    return predictions, selected


def train_one_update(
    native: torch.nn.Module,
    wrapper: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    records: Iterable[dict],
    update: int,
    device: torch.device,
) -> dict:
    """Run one update from two microbatches."""
    records = list(records)
    if len(records) != 2:
        raise ValueError("Stage 1 uses exactly two microbatches per optimizer update")
    trainable = [(name, parameter) for name, parameter in native.named_parameters() if parameter.requires_grad]
    if not trainable or any(not (name.endswith(".A") or name.endswith(".B")) for name, _ in trainable):
        raise ValueError("only LoRA A/B tensors may be trainable")
    frozen_versions = {
        name: (id(parameter), parameter._version)
        for name, parameter in native.named_parameters()
        if not parameter.requires_grad
    }
    optimizer.zero_grad(set_to_none=True)
    lr = learning_rate(update)
    for group in optimizer.param_groups:
        group["lr"] = lr
    metrics = []
    for record in records:
        batch = _to_device(record["batch"], device)
        predictions, selected = _forward(wrapper, batch, record["sample"], device)
        losses = criterion(predictions, batch, schedule_progress(update))
        objective = losses.get("loss_objective")
        if not isinstance(objective, torch.Tensor) or not objective.requires_grad or not torch.isfinite(objective):
            raise ValueError("inactive or non-finite Stage-1 objective")
        (objective / 2).backward()
        metrics.append({
            "loss": float(objective.detach()),
            "loss_camera": float(losses["loss_camera"].detach()),
            "loss_depth": float(losses["loss_depth"].detach()),
            "loss_tile_depth": float(losses["loss_tile_depth"].detach()),
            "selected_tiles": selected,
        })
    for name, parameter in trainable:
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise ValueError(f"missing or non-finite gradient: {name}")
    if not any(bool(parameter.grad.abs().any()) for name, parameter in trainable if name.endswith(".B")):
        raise ValueError("all LoRA B gradients are zero")
    norm = torch.nn.utils.clip_grad_norm_(
        [parameter for _, parameter in trainable], max_norm=1.0, error_if_nonfinite=True
    )
    optimizer.step()
    current_frozen = {
        name: (id(parameter), parameter._version)
        for name, parameter in native.named_parameters()
        if not parameter.requires_grad
    }
    if current_frozen != frozen_versions:
        raise RuntimeError("a frozen base, CameraHead, or DenseHead parameter changed")
    return {
        "step": update + 1,
        "lr": lr,
        "gradient_norm": float(norm),
        "loss": sum(row["loss"] for row in metrics) / 2,
        "loss_camera": sum(row["loss_camera"] for row in metrics) / 2,
        "loss_depth": sum(row["loss_depth"] for row in metrics) / 2,
        "loss_tile_depth": sum(row["loss_tile_depth"] for row in metrics) / 2,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save(native, optimizer, step: int, manifest: Path, output: Path) -> None:
    from vggt_omega.models.attention_lora import adapter_state

    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "magnifier-stage1-v1",
        "step": step,
        "manifest_sha256": _sha256(manifest),
        "adapter": adapter_state(native),
        "optimizer": optimizer.state_dict(),
        "rng_state": torch.get_rng_state(),
    }, output)


def _load_resume(native, optimizer, manifest: Path, checkpoint: Path) -> int:
    from vggt_omega.models.attention_lora import load_adapter_state

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("format") != "magnifier-stage1-v1" or state.get("manifest_sha256") != _sha256(manifest):
        raise ValueError("resume checkpoint does not match this Stage-1 manifest")
    load_adapter_state(native, state["adapter"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng_state"])
    return int(state["step"])


def _checkpoint_steps(value: str | None, total: int) -> set[int]:
    if value is None:
        steps = {step for step in DEFAULT_CHECKPOINTS if step <= total}
    else:
        steps = {int(item) for item in value.split(",") if item.strip()}
        if any(step < 1 or step > total for step in steps):
            raise ValueError("checkpoint steps must lie within the requested training run")
    steps.add(total)
    return steps


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--checkpoint-steps", help="comma-separated steps; defaults to milestone steps")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.steps < 1:
        raise ValueError("--steps must be positive")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dataset = Stage1ManifestDataset(args.manifest)
    if len(dataset) < 2 * args.steps:
        raise ValueError(f"manifest needs at least {2 * args.steps} records for {args.steps} updates")

    from vggt_omega.release import load_model
    from vggt_omega.models.tile_depth_lora import TileDepthLoss

    native, wrapper = load_model(
        base_checkpoint=args.base_checkpoint,
        adapter_checkpoint=None,
        camera_checkpoint=None,
        device=str(device),
    )
    trainable = configure_stage1_trainability(native)
    wrapper.train()
    optimizer = torch.optim.AdamW(
        [parameter for _, parameter in trainable], lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0
    )
    criterion = TileDepthLoss(MultitaskLoss(**loss_recipe())).to(device)
    start = _load_resume(native, optimizer, args.manifest.resolve(), args.resume) if args.resume else 0
    if start >= args.steps:
        raise ValueError("resume checkpoint is already at or beyond --steps")

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = _checkpoint_steps(args.checkpoint_steps, args.steps)
    log_path = output / "train.jsonl"
    with log_path.open("a", encoding="utf-8") as log:
        for update in range(start, args.steps):
            records = (dataset[2 * update], dataset[2 * update + 1])
            row = train_one_update(native, wrapper, optimizer, criterion, records, update, device)
            log.write(json.dumps(row, sort_keys=True) + "\n")
            log.flush()
            print(json.dumps(row, sort_keys=True), flush=True)
            if update + 1 in checkpoints:
                _save(native, optimizer, update + 1, args.manifest.resolve(), output / "checkpoints" / f"stage1_step_{update + 1:06d}.pt")

    from vggt_omega.models.attention_lora import adapter_state
    torch.save(adapter_state(native), output / "adapter_final.pt")


if __name__ == "__main__":
    main()
