"""Selective tile decoding and normalized tile depth loss."""
import torch

from training.train_utils.normalization import _normalize_scene_differentiable
from vggt_omega.models.two_layer_lora import TwoLayerLoRAVGGTOmega


class SelectiveTileDepthVGGTOmega(TwoLayerLoRAVGGTOmega):
    def __init__(self, native_model):
        super().__init__(native_model)
        self._tile_cache = None
        self._capture_tiles = False

    def _run_attention(self, *args):
        global_cache, tile_cache = super()._run_attention(*args)
        if self._capture_tiles:
            self._tile_cache = tile_cache
        return global_cache, tile_cache

    def forward(self, images, tile_images, parent_frame_id, source_to_global, source_to_tile,
                crop_boxes, source_sizes, *, tile_indices=None):
        if tile_indices is None:
            return super().forward(images, tile_images, parent_frame_id, source_to_global,
                                   source_to_tile, crop_boxes, source_sizes)
        indices = list(tile_indices)
        if (not indices or len(set(indices)) != len(indices)
                or any(not isinstance(i, int) or i < 0 or i >= len(tile_images) for i in indices)):
            raise ValueError('invalid selected tile indices')
        if self.native_model.dense_head is None:
            raise ValueError('tile decoding requires a dense head')
        self._capture_tiles = True
        try:
            output = self._forward_impl(images, tile_images, parent_frame_id, source_to_global,
                                        source_to_tile, crop_boxes, source_sizes, decode_tiles=False)
            depths, confidences = [], []
            with torch.autocast(device_type=images.device.type, enabled=False):
                for i in indices:
                    cache = [entry[i] if entry is not None else None for entry in self._tile_cache]
                    depth, confidence = self.native_model.dense_head(
                        cache, images=tile_images[i][None, None], patch_token_start=17)
                    depths.append(depth[0, 0]); confidences.append(confidence[0, 0])
            output['tile_depth'] = depths
            output['tile_depth_conf'] = confidences
            return output
        finally:
            self._tile_cache = None
            self._capture_tiles = False


class TileDepthLoss(torch.nn.Module):
    """Wrap the native criterion; sidecar contains depth, mask and optional group_index."""
    def __init__(self, native_loss):
        super().__init__()
        self.native_loss = native_loss

    def forward(self, predictions, batch, schedule_progress):
        if 'tile_supervision' not in predictions:
            return self.native_loss(predictions, batch, schedule_progress)
        side = predictions['tile_supervision']
        depths, masks = side['depth'], side['mask']
        pred = predictions['tile_depth']
        if (not isinstance(depths, torch.Tensor) or not isinstance(masks, torch.Tensor)
                or depths.ndim != 3 or masks.shape != depths.shape or masks.dtype != torch.bool
                or len(pred) != len(depths) or len(pred) == 0):
            raise ValueError('invalid tile supervision shapes')
        groups = side.get('group_index')
        if groups is None:
            if batch['extrinsics'].shape[0] != 1:
                raise ValueError('group indices required for multiple groups')
            groups = torch.zeros(len(pred), dtype=torch.long, device=depths.device)
        if (not isinstance(groups, torch.Tensor) or groups.dtype != torch.long or groups.shape != (len(pred),)
                or (groups < 0).any() or (groups >= batch['extrinsics'].shape[0]).any()):
            raise ValueError('invalid tile group indices')
        with torch.no_grad():
            scale, valid = _normalize_scene_differentiable(batch['extrinsics'], batch['world_points'],
                batch['depths'], batch['point_masks'], scale_only=True, rel_to_first_cam=True)
            for key in ('valid_seq_mask', 'depth_train_mask'):
                if key in batch:
                    mask = batch[key]
                    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.shape != valid.shape:
                        raise ValueError(f'invalid {key}')
                    valid = valid & mask
            if not valid[groups].all():
                raise ValueError('invalid tile supervision group scale or training mask')
        losses = []
        for i, value in enumerate(pred):
            mask, target = masks[i], depths[i]
            if value.shape != (*target.shape, 1) or mask.sum() < 100:
                raise ValueError('invalid tile prediction shape or insufficient valid pixels')
            value = value[..., 0]
            if (not torch.isfinite(value).all() or not torch.isfinite(target[mask]).all()
                    or (target[mask] <= 0).any()):
                raise ValueError('invalid tile prediction or target')
            target = target[mask] / scale[groups[i]]
            error = (value[mask] - target).abs()
            losses.append((error + .2 * error / target.clamp_min(1e-6)).mean())
        tile_loss = torch.stack(losses).mean()
        result = self.native_loss(predictions, batch, schedule_progress)
        result['loss_objective'] = result['loss_objective'] + tile_loss
        result['loss_tile_depth'] = tile_loss
        return result
