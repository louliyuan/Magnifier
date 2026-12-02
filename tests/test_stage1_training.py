import torch
from torch import nn

from training.train_stage1 import (
    configure_stage1_trainability,
    learning_rate,
    loss_recipe,
    schedule_progress,
    train_one_update,
)
from test_stage1_data import make_record


class Attention(nn.Module):
    def __init__(self, generator):
        super().__init__()
        from vggt_omega.models.attention_lora import AttentionLoRA
        self.qkv = AttentionLoRA(nn.Linear(4, 12), 8, 8, generator)
        self.proj = AttentionLoRA(nn.Linear(4, 4), 4, 4, generator)
        # Make every adapter conform to the paper release recipe.
        self.proj.rank = 8
        self.proj.alpha = 8
        self.proj.A = nn.Parameter(torch.randn(8, 4, generator=generator) * 0.01)
        self.proj.B = nn.Parameter(torch.zeros(4, 8))


class Block(nn.Module):
    def __init__(self, generator):
        super().__init__()
        self.attn = Attention(generator)


class TinyNative(nn.Module):
    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.aggregator = nn.Module()
        self.aggregator.depth = 1
        self.aggregator.frame_blocks = nn.ModuleList([Block(generator)])
        self.aggregator.inter_frame_blocks = nn.ModuleList([Block(generator)])
        self.camera_head = nn.Linear(1, 1)
        self.dense_head = nn.Linear(1, 1)


class TinyWrapper(nn.Module):
    def __init__(self, native):
        super().__init__()
        self.native_model = native

    def forward(self, images, tile_images, parent_frame_id, source_to_global, source_to_tile,
                crop_boxes, source_sizes, *, tile_indices):
        x = images.new_ones(1, 1, 4)
        values = []
        for blocks in (self.native_model.aggregator.frame_blocks,
                       self.native_model.aggregator.inter_frame_blocks):
            for block in blocks:
                values.append(block.attn.qkv(x).mean())
                values.append(block.attn.proj(x).mean())
        signal = torch.stack(values).sum()
        return {
            "pose_enc": signal.reshape(1, 1, 1),
            "depth": signal.reshape(1, 1, 1, 1, 1),
            "tile_depth": [signal.expand(10, 10, 1) for _ in tile_indices],
        }


class TinyCriterion(nn.Module):
    def forward(self, predictions, batch, schedule_progress):
        camera = (predictions["pose_enc"] - 1).square().mean()
        depth = (predictions["depth"] - 1).square().mean()
        tile = torch.stack([(value - 1).square().mean() for value in predictions["tile_depth"]]).mean()
        return {
            "loss_camera": camera,
            "loss_depth": depth,
            "loss_tile_depth": tile,
            "loss_objective": camera + depth + tile,
        }


def test_archive_recipe_and_schedule():
    recipe = loss_recipe()
    assert recipe["camera"]["weight"] == 5.0
    assert recipe["depth"]["weight"] == 5.0
    assert recipe["depth"]["rel_l1_loss_ratio"] == 0.2
    assert learning_rate(0) == 1e-5
    assert learning_rate(9) == 1e-4
    assert schedule_progress(199) == 0.995
    assert schedule_progress(1000) == 0.995


def test_optimizer_step_changes_only_attention_lora():
    native = TinyNative()
    wrapper = TinyWrapper(native)
    trainable = configure_stage1_trainability(native)
    before = {name: value.detach().clone() for name, value in native.named_parameters()}
    optimizer = torch.optim.AdamW([value for _, value in trainable], lr=1e-4, weight_decay=0)
    row = train_one_update(
        native, wrapper, optimizer, TinyCriterion(), [make_record(), make_record()], 0, torch.device("cpu")
    )
    assert row["step"] == 1 and row["loss_tile_depth"] > 0
    assert any(not torch.equal(value, before[name]) for name, value in native.named_parameters() if name.endswith(".B"))
    assert all(torch.equal(value, before[name]) for name, value in native.named_parameters() if not value.requires_grad)


def test_original_tile_depth_loss_adds_unweighted_tile_term():
    from vggt_omega.models.tile_depth_lora import TileDepthLoss

    class NativeLoss(nn.Module):
        def forward(self, predictions, batch, schedule_progress):
            base = predictions["depth"].sum() * 0 + 2.0
            return {"loss_camera": base, "loss_depth": base, "loss_objective": base}

    record = make_record()
    predictions = {
        "depth": torch.ones(1, 2, 10, 10, 1, requires_grad=True),
        "tile_depth": [torch.ones(10, 10, 1, requires_grad=True) for _ in range(2)],
        "tile_supervision": {
            "depth": record["sample"]["tile_depth"],
            "mask": record["sample"]["tile_valid_mask"],
        },
    }
    result = TileDepthLoss(NativeLoss())(predictions, record["batch"], 0.0)
    assert torch.isfinite(result["loss_tile_depth"])
    torch.testing.assert_close(result["loss_objective"], 2.0 + result["loss_tile_depth"])


def test_original_multitask_loss_has_camera_and_depth_gradients():
    from training.losses import MultitaskLoss

    height = width = 16
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    world = torch.stack(((x - 8) / 20, (y - 8) / 20, torch.ones_like(x)), dim=-1).float()
    images = torch.ones(1, 2, 3, height, width)
    depth = torch.ones(1, 2, height, width)
    intrinsics = torch.tensor([[20.0, 0, 8], [0, 20.0, 8], [0, 0, 1.0]]).reshape(1, 1, 3, 3).repeat(1, 2, 1, 1)
    extrinsics = torch.eye(3, 4).reshape(1, 1, 3, 4).repeat(1, 2, 1, 1)
    extrinsics[0, 1, 0, 3] = 0.1
    batch = {
        "images": images,
        "depths": depth,
        "point_masks": torch.ones_like(depth, dtype=torch.bool),
        "world_points": world.reshape(1, 1, height, width, 3).repeat(1, 2, 1, 1, 1),
        "intrinsics": intrinsics,
        "extrinsics": extrinsics,
        "depth_train_mask": torch.tensor([True]),
        "valid_seq_mask": torch.tensor([True]),
        "is_synthetic": torch.tensor([False]),
    }
    pose = torch.tensor([0.1, 0.1, 0.1, 1.0, 0, 0, 0, 1.0, 1.0]).reshape(1, 1, 9).repeat(1, 2, 1).requires_grad_()
    predicted_depth = torch.full((1, 2, height, width, 1), 2.0, requires_grad=True)
    losses = MultitaskLoss(**loss_recipe())(
        {"pose_enc_list": [pose], "depth": predicted_depth}, batch, schedule_progress=0.0
    )
    gradients = torch.autograd.grad(losses["loss_objective"], (pose, predicted_depth))
    assert torch.isfinite(losses["loss_objective"])
    assert all(torch.isfinite(gradient).all() and gradient.abs().sum() > 0 for gradient in gradients)
