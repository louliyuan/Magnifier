# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

from pathlib import Path

import pytest
import torch

from training.train_stage2 import (
    camera_loss_recipe,
    configure_camera_head_training,
    load_training_checkpoint,
    save_training_checkpoint,
    step_camera_head,
)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Linear(4, 4)
        self.attention_lora = torch.nn.Linear(4, 4, bias=False)
        self.camera_head = torch.nn.Linear(4, 2)
        self.dense_head = torch.nn.Linear(4, 1)

    def forward(self, inputs):
        features = self.attention_lora(self.backbone(inputs))
        return self.camera_head(features)


def test_stage2_freezes_everything_except_original_camera_head():
    model = TinyModel().train()

    parameters = configure_camera_head_training(model)

    assert set(parameters) == {"camera_head.weight", "camera_head.bias"}
    assert model.camera_head.training
    assert not model.backbone.training
    assert not model.attention_lora.training
    assert not model.dense_head.training
    assert all(parameter.requires_grad for parameter in parameters.values())
    assert all(
        not parameter.requires_grad
        for name, parameter in model.named_parameters()
        if not name.startswith("camera_head.")
    )


def test_camera_only_step_updates_camera_head_and_keeps_backbone_lora_dense_frozen():
    torch.manual_seed(0)
    model = TinyModel()
    parameters = configure_camera_head_training(model)
    optimizer = torch.optim.AdamW(parameters.values(), lr=1e-2, weight_decay=0.0)
    frozen_before = {
        name: value.detach().clone()
        for name, value in model.state_dict().items()
        if not name.startswith("camera_head.")
    }
    camera_before = {
        name: value.detach().clone()
        for name, value in model.camera_head.state_dict().items()
    }

    prediction = model(torch.randn(3, 4))
    loss = torch.nn.functional.mse_loss(prediction, torch.zeros_like(prediction))
    grad_norm = step_camera_head(loss, optimizer, parameters.values(), max_grad_norm=1.0)

    assert grad_norm > 0
    assert any(
        not torch.equal(value, camera_before[name])
        for name, value in model.camera_head.state_dict().items()
    )
    assert all(
        torch.equal(value, frozen_before[name])
        for name, value in model.state_dict().items()
        if name in frozen_before
    )


def test_stage2_checkpoint_roundtrip_uses_loader_compatible_camera_head_key(tmp_path: Path):
    model = TinyModel()
    parameters = configure_camera_head_training(model)
    optimizer = torch.optim.AdamW(parameters.values(), lr=1e-5, weight_decay=0.0)
    checkpoint_path = tmp_path / "camera_head_step_000001.pt"
    expected = {
        name: value.detach().clone()
        for name, value in model.camera_head.state_dict().items()
    }

    save_training_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        step=1,
        data_step=7,
        config={
            "base_checkpoint": "base.pt",
            "adapter_checkpoint": "adapter.pt",
            "base_identity": "base-sha256",
            "adapter_identity": "adapter-sha256",
        },
    )
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert payload["format_version"] == 1
    assert payload["stage"] == "stage2_camera_head"
    assert set(payload["camera_head"]) == set(expected)

    with torch.no_grad():
        for value in model.camera_head.parameters():
            value.zero_()
    step, data_step = load_training_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        expected_identity={
            "base_identity": "base-sha256",
            "adapter_identity": "adapter-sha256",
        },
    )

    assert (step, data_step) == (1, 7)
    assert all(
        torch.equal(value, expected[name])
        for name, value in model.camera_head.state_dict().items()
    )


def test_stage2_resume_rejects_a_different_base_or_adapter(tmp_path: Path):
    model = TinyModel()
    parameters = configure_camera_head_training(model)
    optimizer = torch.optim.AdamW(parameters.values(), lr=1e-5, weight_decay=0.0)
    checkpoint_path = tmp_path / "camera_head.pt"
    save_training_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        step=1,
        data_step=1,
        config={"base_identity": "base-a", "adapter_identity": "adapter-a"},
    )

    with pytest.raises(ValueError, match="identity mismatch"):
        load_training_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            expected_identity={
                "base_identity": "base-b",
                "adapter_identity": "adapter-a",
            },
        )


def test_camera_loss_recipe_matches_two_stage_training():
    assert camera_loss_recipe() == {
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
