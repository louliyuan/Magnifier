"""Shared tiny fixtures for tile-attention CPU tests."""
import torch
from torch import nn


class Spy(nn.Module):
    def __init__(self, delta):
        super().__init__()
        self.delta = delta
        self.seen = []

    def forward(self, x, rope):
        self.seen.append((x.detach().clone(), rope))
        return x + self.delta


class Base:
    def __init__(self):
        self.depth = 2
        self.frame_blocks = [Spy(1), Spy(1)]
        self.inter_frame_blocks = [Spy(10), Spy(10)]
        self.cached_layer_indices = {0, 1}
        self.inter_frame_attention_types = ["global", "global"]
        self.patch_token_start = 17

    def _run_block(self, block, tokens, rope):
        return block(tokens, rope)


class Mixing(nn.Module):
    def forward(self, x, rope):
        return x + x.mean(dim=1, keepdim=True)


class ToyAggregator(nn.Module):
    def __init__(self):
        super().__init__()
        from vggt_omega.models.layers import RopePositionEmbedding
        self.patch_size, self.embed_dim, self.depth, self.patch_token_start = 16, 16, 2, 17
        self.cached_layer_indices = {0, 1}
        self.inter_frame_attention_types = ["global", "global"]
        self.rope_embed = RopePositionEmbedding(embed_dim=16, num_heads=1, normalize_coords='max', dtype=torch.float32)
        self.camera_token = nn.Parameter(torch.ones(1, 2, 1, 16))
        self.register_token = nn.Parameter(torch.ones(1, 2, 16, 16))
        self.frame_blocks = nn.ModuleList([Mixing(), Mixing()])
        self.inter_frame_blocks = nn.ModuleList([Mixing(), Mixing()])

    def _run_block(self, block, x, rope):
        return block(x, rope)

    def encode_patch_tokens(self, images):
        b, f, _, h, w = images.shape
        values = torch.nn.functional.avg_pool2d(images.flatten(0, 1).mean(1, keepdim=True), 16)
        return values.flatten(2).transpose(1, 2).repeat(1, 1, 16).view(b, f, -1, 16), (h // 16, w // 16)


class ToyNative(nn.Module):
    def __init__(self):
        super().__init__()
        self.aggregator = ToyAggregator()
        self.autocast = True
        self.dense_head = ToyDense()
        self.camera_head = ToyCamera()
        self.text_alignment_head = None

    def forward(self, images, **kwargs):
        return {'depth': images[:, :, :1, :, :], 'depth_conf': images[:, :, 0], 'pose_enc': images.mean((-1, -2, -3))}


class ToyDense(nn.Module):
    def forward(self, cache, images, patch_token_start):
        patches = cache[-1][:, :, patch_token_start:, -1]
        h, w = images.shape[-2:]
        depth = patches.reshape(images.shape[0], images.shape[1], h // 16, w // 16, 1)
        return depth, depth[..., 0]


class ToyCamera(nn.Module):
    def forward(self, cache, patch_token_start):
        return cache[-1][:, :, 0, -1:]
