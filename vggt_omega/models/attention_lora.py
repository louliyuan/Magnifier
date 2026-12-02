"""Attention-only LoRA for a strictly loaded native VGGT-Omega model."""
import math
import hashlib
import torch
from torch import nn
from torch.nn import functional as F


class AttentionLoRA(nn.Module):
    def __init__(self, base, rank, alpha, generator):
        super().__init__()
        self.base = base
        self.in_features, self.out_features = base.in_features, base.out_features
        self.rank, self.alpha = rank, alpha
        self.A = nn.Parameter(torch.empty(rank, self.in_features, dtype=torch.float32).normal_(0, .01, generator=generator).to(base.weight.device))
        self.B = nn.Parameter(torch.zeros(self.out_features, rank, dtype=torch.float32, device=base.weight.device))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * (self.alpha / self.rank)


def _targets(model):
    base = model.aggregator
    if not isinstance(base.depth, int) or base.depth < 1:
        raise ValueError('invalid aggregator depth')
    found = []
    for group in ('frame_blocks', 'inter_frame_blocks'):
        blocks = getattr(base, group)
        if len(blocks) != base.depth:
            raise ValueError('invalid block count')
        for i, block in enumerate(blocks):
            qkv, proj = block.attn.qkv, block.attn.proj
            if (not isinstance(qkv, nn.Linear) or not isinstance(proj, nn.Linear)
                    or qkv.out_features != 3 * qkv.in_features
                    or proj.in_features != qkv.in_features or proj.out_features != qkv.in_features):
                raise ValueError('unsupported or already injected attention target')
            for name in ('qkv', 'proj'):
                module = getattr(block.attn, name)
                if not isinstance(module, nn.Linear):
                    raise ValueError('unsupported or already injected attention target')
                found.append((f'aggregator.{group}.{i}.attn.{name}', block.attn, name, module))
    return sorted(found, key=lambda x: x[0])


def inject_attention_lora(model, checkpoint_path, base_identity, *, rank=8, alpha=8):
    if not isinstance(base_identity, str) or len(base_identity) != 64 or any(c not in '0123456789abcdef' for c in base_identity):
        raise ValueError('base SHA256 required')
    targets = _targets(model)
    if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1 or any(rank > min(m.in_features, m.out_features) for _, _, _, m in targets):
        raise ValueError('invalid rank')
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool):
        raise ValueError('invalid alpha')
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('invalid alpha')
    digest = hashlib.sha256()
    with open(checkpoint_path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
        if digest.hexdigest() != base_identity:
            raise ValueError('base checkpoint SHA256 mismatch')
        f.seek(0)
        base_state = torch.load(f, map_location='cpu', weights_only=True)
    model.load_state_dict(base_state, strict=True)
    model.requires_grad_(False)
    generator = torch.Generator(device='cpu').manual_seed(0)
    for _, parent, name, linear in targets:
        setattr(parent, name, AttentionLoRA(linear, rank, alpha, generator))
    model._attention_lora_identity = base_identity
    return model


def _adapters(model):
    base = model.aggregator
    names = [f'aggregator.{group}.{i}.attn.{name}' for group in ('frame_blocks', 'inter_frame_blocks') for i in range(base.depth) for name in ('qkv', 'proj')]
    try:
        result = [(name, model.get_submodule(name)) for name in sorted(names)]
    except AttributeError as error:
        raise ValueError('incomplete adapter targets') from error
    if any(not isinstance(m, AttentionLoRA) for _, m in result):
        raise ValueError('incomplete adapter targets')
    return result


def adapter_state(model):
    adapters = _adapters(model)
    return {'base_identity': model._attention_lora_identity,
            'rank': adapters[0][1].rank, 'alpha': adapters[0][1].alpha,
            'tensors': {f'{n}.{part}': getattr(m, part).detach().cpu().clone() for n, m in adapters for part in ('A', 'B')}}


def load_adapter_state(model, state):
    expected = adapter_state(model)
    if not isinstance(state, dict) or set(state) != set(expected) or any(state[k] != expected[k] for k in ('base_identity', 'rank', 'alpha')):
        raise ValueError('adapter metadata mismatch')
    tensors = state['tensors']
    if not isinstance(tensors, dict) or set(tensors) != set(expected['tensors']):
        raise ValueError('adapter targets mismatch')
    for name, value in tensors.items():
        target = expected['tensors'][name]
        if not isinstance(value, torch.Tensor) or value.shape != target.shape or value.dtype != target.dtype or not torch.isfinite(value).all():
            raise ValueError('invalid adapter tensor')
    with torch.no_grad():
        for name, module in _adapters(model):
            for part in ('A', 'B'):
                getattr(module, part).copy_(tensors[f'{name}.{part}'])


def save_adapter(model, path):
    state = adapter_state(model)
    with open(path, 'xb') as file:
        torch.save(state, file)


def load_adapter(model, path):
    load_adapter_state(model, torch.load(path, map_location='cpu', weights_only=True))


def validate_adapter_trainability(model):
    adapters = _adapters(model)
    expected = [getattr(module, part) for _, module in adapters for part in ('A', 'B')]
    expected_ids = {id(p) for p in expected}
    if (len(expected_ids) != len(expected)
            or any(not p.requires_grad for p in expected)
            or {id(p) for p in model.parameters() if p.requires_grad} != expected_ids):
        raise ValueError('only complete attention LoRA adapters may be trainable')
