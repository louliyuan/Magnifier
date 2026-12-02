"""Weight loading for the two-stage, 19G5R Magnifier paper model."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from vggt_omega.models import VGGTOmega
from vggt_omega.models.attention_lora import inject_attention_lora, load_adapter
from vggt_omega.models.tile_depth_lora import SelectiveTileDepthVGGTOmega

REGISTER_LAYERS = (2, 6, 9, 14, 20)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(
    base_checkpoint: str | Path,
    adapter_checkpoint: str | Path | None = None,
    camera_checkpoint: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> tuple[VGGTOmega, SelectiveTileDepthVGGTOmega]:
    """Load a local VGGT-Ω 1B checkpoint, 8/8 attention adapters and optional CameraHead.

    With no adapter checkpoint, initialize the A/B parameters for Stage 1.
    The model starts in evaluation mode; Stage 1 explicitly enables training.
    """
    device = torch.device(device)
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("device must be CPU or CUDA")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if camera_checkpoint is not None and adapter_checkpoint is None:
        raise ValueError("a Stage-2 CameraHead checkpoint requires its Stage-1 adapter")
    base_identity = sha256_file(base_checkpoint)
    native = VGGTOmega(autocast=device.type == "cuda")
    types = native.aggregator.inter_frame_attention_types
    if tuple(types) != tuple("register" if i in REGISTER_LAYERS else "global" for i in range(24)):
        raise RuntimeError("the paper model requires the native 19G5R schedule")
    inject_attention_lora(native, base_checkpoint, base_identity, rank=8, alpha=8)
    if adapter_checkpoint is not None:
        load_adapter(native, adapter_checkpoint)
    if camera_checkpoint is not None:
        state = torch.load(camera_checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not isinstance(state.get("camera_head"), dict):
            raise ValueError("expected a checkpoint containing the camera_head state dict")
        config = state.get("config", {})
        if not isinstance(config, dict):
            raise ValueError("invalid CameraHead checkpoint configuration")
        if "base_identity" in config and config["base_identity"] != base_identity:
            raise ValueError("CameraHead base checkpoint mismatch")
        if "adapter_identity" in config and config["adapter_identity"] != sha256_file(adapter_checkpoint):
            raise ValueError("CameraHead adapter checkpoint mismatch")
        if any(not torch.is_tensor(tensor) or not torch.isfinite(tensor).all() for tensor in state["camera_head"].values()):
            raise ValueError("invalid CameraHead weight tensor")
        native.camera_head.load_state_dict(state["camera_head"], strict=True)

    wrapper = SelectiveTileDepthVGGTOmega(native).to(device).eval()
    return native, wrapper
