import torch

from tile_attention_fixtures import Base
from vggt_omega.models.two_layer_tile_attention import run_two_stage


def test_register_round_only_updates_special_cross_view():
    base = Base()
    base.inter_frame_attention_types = ["register", "global"]
    special = torch.zeros(1, 2, 17, 1)
    patches = torch.tensor([[[[10.0]], [[20.0]]]])
    tiles = [torch.full((1, 2, 1), 30.0), torch.full((1, 3, 1), 40.0)]
    rope = [(torch.zeros(t.shape[1], 1), torch.ones(t.shape[1], 1)) for t in tiles]
    global_cache, tile_cache = run_two_stage(base, special, patches, tiles, [1, 0], rope, rope)
    assert [block.seen[0][0].shape[1] for block in base.frame_blocks] == [20, 20]
    assert [block.seen[0][0].shape[1] for block in base.inter_frame_blocks] == [34, 41]
    assert global_cache[0][0, 0, 0].tolist() == [1, 11]
    assert global_cache[0][0, 0, -1].tolist() == [10, 10]
    assert tile_cache[0][0][0, 0, -1].tolist() == [31, 31]
    assert global_cache[1][0, 0, -1].tolist() == [10, 20]
    assert tile_cache[1][0][0, 0, -1].tolist() == [32, 42]


def test_tile_wrapper_same_parameters_and_tile_shapes():
    from tile_attention_fixtures import ToyNative
    from vggt_omega.models.two_layer_tile_attention import TwoLayerTileVGGTOmega

    native = ToyNative().eval()
    native.autocast = False
    wrapper = TwoLayerTileVGGTOmega(native).eval()
    assert {id(p) for p in native.parameters()} == {id(p) for p in wrapper.parameters()}
    images = torch.ones(1, 2, 3, 16, 16)
    identity = torch.eye(3)
    no_tiles = wrapper(images, [], [], [identity] * 2, [], [], [(32, 16)] * 2)
    for key, value in native(images).items():
        torch.testing.assert_close(no_tiles[key], value)
    depths = wrapper(
        images, [torch.ones(3, 16, 16), torch.ones(3, 16, 32)], [1, 0],
        [identity] * 2, [identity] * 2, [(0, 0, 16, 16), (0, 0, 32, 16)], [(32, 16)] * 2,
    )
    assert depths["depth"].shape == (1, 2, 1, 1, 1)
    assert [t.shape for t in depths["tile_depth"]] == [(1, 1, 1), (1, 2, 1)]
    assert depths["camera_and_register_tokens"].shape == (1, 2, 17, 32)


def test_paper_schedule_and_20k_tile_plan():
    from vggt_omega.highres.tiling import plan_tiles
    from vggt_omega.models import VGGTOmega
    from vggt_omega.release import REGISTER_LAYERS

    with torch.device("meta"):
        model = VGGTOmega(autocast=False)
    schedule = model.aggregator.inter_frame_attention_types
    assert schedule.count("global") == 19
    assert tuple(i for i, mode in enumerate(schedule) if mode == "register") == REGISTER_LAYERS
    assert REGISTER_LAYERS == (2, 6, 9, 14, 20)
    sizes = [(4096, 2160), (6048, 4032), (14144, 10560), (20544, 14016)]
    tiles = plan_tiles(sizes, image_resolution=512, overlap=0.25)
    assert {tile.parent_frame_id for tile in tiles} == set(range(len(sizes)))
    for i, (width, height) in enumerate(sizes):
        boxes = [tile.crop_box for tile in tiles if tile.parent_frame_id == i]
        assert max(box[2] for box in boxes) == width and max(box[3] for box in boxes) == height
        assert min(box[0] for box in boxes) == min(box[1] for box in boxes) == 0


def test_portable_checkpoint_pair(tmp_path, monkeypatch):
    import pytest
    from torch import nn
    from test_attention_lora import Model
    from vggt_omega import release
    from vggt_omega.models.attention_lora import save_adapter

    class TinyNative(Model):
        def __init__(self, autocast):
            super().__init__(24)
            self.autocast = autocast
            self.aggregator.inter_frame_attention_types = [
                "register" if i in release.REGISTER_LAYERS else "global" for i in range(24)
            ]
            self.camera_head = nn.Linear(8, 1)
            self.dense_head = nn.Linear(8, 1)

    monkeypatch.setattr(release, "VGGTOmega", TinyNative)
    base, adapter, camera = (tmp_path / p for p in ("base.pt", "adapter.pt", "camera.pt"))
    torch.save(TinyNative(autocast=False).state_dict(), base)
    native, wrapper = release.load_model(base)
    assert not wrapper.training and not native.camera_head.training and not native.dense_head.training
    assert all(name.endswith((".A", ".B")) for name, p in native.named_parameters() if p.requires_grad)
    save_adapter(native, adapter)
    values = {key: torch.ones_like(value) for key, value in native.camera_head.state_dict().items()}
    config = {"base_identity": release.sha256_file(base), "adapter_identity": release.sha256_file(adapter)}
    torch.save({"camera_head": values, "config": config}, camera)
    new_native, _ = release.load_model(base, adapter, camera)
    for key, value in new_native.camera_head.state_dict().items():
        torch.testing.assert_close(value, values[key])
    torch.save({"camera_head": values, "config": {**config, "adapter_identity": "0" * 64}}, camera)
    with pytest.raises(ValueError, match="adapter checkpoint mismatch"):
        release.load_model(base, adapter, camera)
