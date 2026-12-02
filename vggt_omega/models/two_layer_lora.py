"""Gradient-enabled two-stage wrapper for attention-only adaptation."""
from vggt_omega.models.two_layer_tile_attention import TwoLayerTileVGGTOmega
from vggt_omega.models.attention_lora import validate_adapter_trainability


class TwoLayerLoRAVGGTOmega(TwoLayerTileVGGTOmega):
    def __init__(self, native_model):
        validate_adapter_trainability(native_model)
        super().__init__(native_model)
        self.native_model.aggregator.use_checkpoint = True
        self.train()

    def train(self, mode=True):
        validate_adapter_trainability(self.native_model)
        super().train(mode)
        self.native_model.aggregator.train(mode)
        if hasattr(self.native_model.aggregator, 'patch_embed'):
            self.native_model.aggregator.patch_embed.eval()
        for name in ('dense_head', 'camera_head', 'text_alignment_head'):
            head = getattr(self.native_model, name, None)
            if head is not None:
                head.eval()
        return self

    def forward(self, images, tile_images, parent_frame_id, source_to_global, source_to_tile, crop_boxes, source_sizes):
        return self._forward_impl(images, tile_images, parent_frame_id, source_to_global, source_to_tile, crop_boxes, source_sizes, decode_tiles=not self.training)
