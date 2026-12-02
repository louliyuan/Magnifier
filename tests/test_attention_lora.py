import copy
import pytest
import torch
from torch import nn


def inject_fixture(model, state, identity, **kwargs):
    import hashlib
    import io
    import tempfile
    from vggt_omega.models.attention_lora import inject_attention_lora
    data = io.BytesIO(); torch.save(state, data); contents = data.getvalue()
    with tempfile.NamedTemporaryFile() as f:
        f.write(contents); f.flush()
        return inject_attention_lora(model, f.name, hashlib.sha256(contents).hexdigest(), **kwargs)
from vggt_omega.models.layers.attention import LinearKMaskedBias

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Module()
        self.attn.qkv = LinearKMaskedBias(8, 24)
        self.attn.proj = nn.Linear(8, 8)

class Model(nn.Module):
    def __init__(self, depth=2):
        super().__init__()
        self.aggregator = nn.Module()
        self.aggregator.depth = depth
        self.aggregator.frame_blocks = nn.ModuleList(Block() for _ in range(depth))
        self.aggregator.inter_frame_blocks = nn.ModuleList(Block() for _ in range(depth))
        self.head = nn.Linear(8, 1)

def test_injection_roundtrip_and_mask():
    from vggt_omega.models.attention_lora import inject_attention_lora, adapter_state, load_adapter_state
    model = Model(); state = copy.deepcopy(model.state_dict()); x = torch.randn(2, 8)
    original = model.aggregator.frame_blocks[0].attn.qkv(x).detach()
    with torch.no_grad():
        model.aggregator.frame_blocks[0].attn.qkv.bias[8:16].fill_(123)
    state = copy.deepcopy(model.state_dict())
    inject_fixture(model, state, 'base')
    wrapped = model.aggregator.frame_blocks[0].attn.qkv
    torch.testing.assert_close(wrapped(x), original)
    assert wrapped.in_features == 8 and wrapped.out_features == 24
    assert torch.count_nonzero(wrapped.base.bias_mask[8:16]) == 0
    assert len([p for p in model.parameters() if p.requires_grad]) == 16
    saved = adapter_state(model)
    other = Model(); inject_fixture(other, state, 'base'); load_adapter_state(other, saved)
    for a, b in zip(adapter_state(model)['tensors'].values(), adapter_state(other)['tensors'].values()):
        torch.testing.assert_close(a, b)
    bad = copy.deepcopy(saved); bad['base_identity'] = 'wrong'
    with pytest.raises(ValueError): load_adapter_state(other, bad)
    bad = copy.deepcopy(saved); bad['tensors'].pop(next(iter(bad['tensors'])))
    with pytest.raises(ValueError): load_adapter_state(other, bad)
    with pytest.raises(ValueError): inject_fixture(model, state, 'base')
    with pytest.raises(ValueError): inject_fixture(Model(), state, 'base', rank=9)

def test_initialization_private_rng_checkpoint_and_strict_load(tmp_path):
    from vggt_omega.models.attention_lora import inject_attention_lora, adapter_state, load_adapter_state, save_adapter, load_adapter
    model = Model(); state = copy.deepcopy(model.state_dict()); torch.manual_seed(112)
    rng = torch.random.get_rng_state().clone(); inject_fixture(model, state, 'sha256:base')
    assert torch.equal(rng, torch.random.get_rng_state())
    gen = torch.Generator().manual_seed(0)
    adapters = adapter_state(model)
    for name in sorted(k for k in adapters['tensors'] if k.endswith('.A')):
        a = adapters['tensors'][name]
        torch.testing.assert_close(a, torch.empty_like(a).normal_(0, .01, generator=gen), rtol=0, atol=0)
    path = tmp_path / 'adapter.pt'; save_adapter(model, path)
    with torch.no_grad(): next(p for n,p in model.named_parameters() if n.endswith('.B')).fill_(1)
    load_adapter(model, path)
    for name, val in adapters['tensors'].items(): torch.testing.assert_close(adapter_state(model)['tensors'][name], val)
    for mutation in ('extra', 'shape', 'dtype', 'rank'):
        bad = copy.deepcopy(adapters)
        if mutation == 'extra': bad['tensors']['extra'] = torch.ones(1)
        if mutation == 'shape': bad['tensors'][next(iter(bad['tensors']))] = torch.ones(1)
        if mutation == 'dtype':
            key = next(iter(bad['tensors'])); bad['tensors'][key] = bad['tensors'][key].double()
        if mutation == 'rank': bad['rank'] = 7
        with pytest.raises(ValueError): load_adapter_state(model, bad)
    invalid = dict(state); invalid.pop(next(iter(invalid)))
    with pytest.raises(RuntimeError): inject_fixture(Model(), invalid, 'sha256:base')


def test_official_target_budget_without_allocating_weights():
    from vggt_omega.models.attention_lora import inject_attention_lora
    with torch.device('meta'):
        model = Model(24)
        for group in (model.aggregator.frame_blocks, model.aggregator.inter_frame_blocks):
            for block in group:
                block.attn.qkv = LinearKMaskedBias(1024, 3072)
                block.attn.proj = nn.Linear(1024, 1024)
    inject_fixture(model, model.state_dict(), 'base')
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) == 192 and sum(p.numel() for p in trainable) == 2359296

def test_rejects_malformed_attention_target_without_freezing():
    from vggt_omega.models.attention_lora import inject_attention_lora
    model = Model(); model.aggregator.frame_blocks[0].attn.qkv = nn.Linear(8, 8)
    state = copy.deepcopy(model.state_dict())
    with pytest.raises(ValueError): inject_fixture(model, state, 'base')
    assert all(p.requires_grad for p in model.parameters())

def test_checkpoint_content_identity_verified_before_loading(tmp_path):
    import hashlib
    from vggt_omega.models.attention_lora import inject_attention_lora
    model = Model(); path = tmp_path / 'base.pt'; torch.save(model.state_dict(), path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError): inject_attention_lora(model, path, '0' * 64)
    assert all(p.requires_grad for p in model.parameters())
    inject_attention_lora(model, path, digest)

def test_save_adapter_refuses_to_overwrite(tmp_path):
    from vggt_omega.models.attention_lora import save_adapter, load_adapter, adapter_state
    model = Model(); inject_fixture(model, copy.deepcopy(model.state_dict()), 'base')
    path = tmp_path / 'adapter.pt'
    save_adapter(model, path); original = path.read_bytes()
    with pytest.raises(FileExistsError): save_adapter(model, path)
    assert path.read_bytes() == original
    load_adapter(model, path)
    assert adapter_state(model)['tensors']
