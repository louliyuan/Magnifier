"""Two stages per native transformer round, sharing native parameters."""
import torch


def run_two_stage(base, special, global_patches, tiles, parent_frame_id, tile_rope, frame_rope):
    """Run frame and global attention with native pre/post-global caches."""
    if special.ndim != 4 or global_patches.ndim != 4 or special.shape[:2] != global_patches.shape[:2]:
        raise ValueError("special and global patches must have matching batch and frame dimensions")
    batch, frames, prefix, channels = special.shape
    if prefix != base.patch_token_start or global_patches.shape[-1] != channels:
        raise ValueError("invalid special or global channel dimensions")
    if len(tiles) != len(parent_frame_id) or len(tiles) != len(tile_rope) or len(tiles) != len(frame_rope):
        raise ValueError("tile metadata lengths must match")
    for tile, parent, local, shared in zip(tiles, parent_frame_id, tile_rope, frame_rope):
        if not isinstance(parent, int) or not 0 <= parent < frames:
            raise ValueError("invalid parent frame id")
        if tile.ndim != 3 or tile.shape[0] != batch or tile.shape[-1] != channels or tile.shape[1] < 1:
            raise ValueError("invalid tile token shape")
        if any(len(r) != 2 or any(x.shape[0] != tile.shape[1] for x in r) for r in (local, shared)):
            raise ValueError("invalid tile RoPE geometry")

    global_cache, tile_cache = [], []
    for layer in range(base.depth):
        before_special, before_tiles = [], [None] * len(tiles)
        for parent in range(frames):
            indices = [i for i, p in enumerate(parent_frame_id) if p == parent]
            pieces = [special[:, parent]] + [tiles[i] for i in indices]
            rope = tuple(torch.cat([frame_rope[i][j] for i in indices], dim=0) for j in range(2)) if indices else None
            updated = base._run_block(base.frame_blocks[layer], torch.cat(pieces, dim=1), rope)
            before_special.append(updated[:, :prefix])
            offset = prefix
            for i in indices:
                count = tiles[i].shape[1]
                before_tiles[i] = updated[:, offset:offset + count]
                offset += count
        special_before = torch.stack(before_special, dim=1)
        mode = base.inter_frame_attention_types[layer]
        if mode == "register":
            # Native register blocks update only the camera and register tokens.
            packed_special = special_before.flatten(1, 2)
            special = base._run_block(base.inter_frame_blocks[layer], packed_special, None).reshape_as(special_before)
            new_global = global_patches
            after_tiles = before_tiles
        elif mode == "global":
            chunks = []
            for parent in range(frames):
                chunks.extend([special_before[:, parent], global_patches[:, parent]])
                chunks.extend(before_tiles[i] for i, p in enumerate(parent_frame_id) if p == parent)
            state = torch.cat(chunks, dim=1)
            state = base._run_block(base.inter_frame_blocks[layer], state, None)
            after_special, after_global, after_tiles = [], [], [None] * len(tiles)
            offset = 0
            for parent in range(frames):
                after_special.append(state[:, offset:offset + prefix]); offset += prefix
                count = global_patches.shape[2]
                after_global.append(state[:, offset:offset + count]); offset += count
                for i, p in enumerate(parent_frame_id):
                    if p == parent:
                        count = tiles[i].shape[1]
                        after_tiles[i] = state[:, offset:offset + count]; offset += count
            special = torch.stack(after_special, dim=1)
            new_global = torch.stack(after_global, dim=1)
        else:
            raise ValueError(f"Unsupported cross-view attention mode: {mode}")
        if layer in base.cached_layer_indices:
            pre = torch.cat((special_before, global_patches), dim=2)
            post = torch.cat((special, new_global), dim=2)
            global_cache.append(torch.cat((pre, post), dim=-1))
            tile_cache.append([
                torch.cat((torch.cat((special_before[:, p], before_tiles[i]), dim=1),
                           torch.cat((special[:, p], after_tiles[i]), dim=1)), dim=-1)[:, None]
                for i, p in enumerate(parent_frame_id)
            ])
        else:
            global_cache.append(None)
            tile_cache.append(None)
        global_patches, tiles = new_global, after_tiles
    return global_cache, tile_cache


def parent_frame_rope(rope, global_grid, tile_grid, patch_size, source_to_global, source_to_tile):
    """Map tile patch centers to the native parent image RoPE coordinate system."""
    import math
    from vggt_omega.highres.geometry import transform_pixels

    if rope.normalize_coords != 'max' or any(getattr(rope, key) is not None for key in ('shift_coords', 'jitter_coords', 'rescale_coords')):
        raise ValueError('parent coordinates require deterministic max-normalized RoPE')
    if len(global_grid) != 2 or len(tile_grid) != 2 or min(*global_grid, *tile_grid, patch_size) <= 0:
        raise ValueError('invalid patch geometry')
    matrices = [torch.as_tensor(m, device=rope.periods.device, dtype=torch.float32) for m in (source_to_global, source_to_tile)]
    if any(m.shape != (3, 3) or not torch.isfinite(m).all() for m in matrices):
        raise ValueError('transforms must be finite 3x3 matrices')
    try:
        inverse = [torch.linalg.inv(m) for m in matrices]
    except RuntimeError as error:
        raise ValueError('transforms must be invertible') from error
    y, x = torch.meshgrid(torch.arange(tile_grid[0], device=rope.periods.device, dtype=rope.dtype),
                          torch.arange(tile_grid[1], device=rope.periods.device, dtype=rope.dtype), indexing='ij')
    xy = torch.stack(((x + .5) * patch_size - .5, (y + .5) * patch_size - .5), -1).flatten(0, 1)
    mapped = transform_pixels(matrices[0] @ inverse[1], xy)
    if not torch.isfinite(mapped).all():
        raise ValueError('mapped coordinates must be finite')
    coords = 2 * ((mapped[:, [1, 0]] + .5) / (patch_size * max(global_grid))) - 1
    angles = (2 * math.pi * coords[..., None] / rope.periods).flatten(-2).tile(2)
    return angles.sin(), angles.cos()


class TwoLayerTileVGGTOmega(torch.nn.Module):
    """Inference-only wrapper around a strictly loaded native model (batch size 1)."""
    def __init__(self, native_model):
        super().__init__()
        self.native_model = native_model

    def _run_attention(self, base, special, patches, tiles, parents, local_ropes, frame_ropes):
        return run_two_stage(base, special, patches, tiles, parents, local_ropes, frame_ropes)

    @torch.inference_mode()
    def forward(self, images, tile_images, parent_frame_id, source_to_global, source_to_tile, crop_boxes, source_sizes):
        if self.training or self.native_model.training:
            raise ValueError('two-layer wrapper requires eval mode')
        return self._forward_impl(images, tile_images, parent_frame_id, source_to_global, source_to_tile, crop_boxes, source_sizes)

    def _forward_impl(self, images, tile_images, parent_frame_id, source_to_global, source_to_tile, crop_boxes, source_sizes, *, decode_tiles=True):
        from vggt_omega.models.aggregator import slice_expand_and_flatten
        if images.ndim == 4:
            images = images.unsqueeze(0)
        if images.ndim != 5 or images.shape[0] != 1 or images.shape[1] < 1 or images.shape[2] != 3:
            raise ValueError('images must have shape [1, frames, 3, height, width]')
        if len(tile_images) != len(parent_frame_id) or len(tile_images) != len(source_to_tile) or len(tile_images) != len(crop_boxes):
            raise ValueError('tile metadata lengths must match')
        if not tile_images:
            return self.native_model(images)
        base = self.native_model.aggregator
        frames = images.shape[1]
        if base.patch_token_start != 17 or len(source_to_global) != frames or len(source_sizes) != frames:
            raise ValueError('expected one camera, sixteen registers and one transform per frame')
        parents = list(parent_frame_id)
        if any(not isinstance(p, int) or not 0 <= p < frames for p in parents):
            raise ValueError('invalid parent frame id')
        for box, parent in zip(crop_boxes, parents):
            values = torch.as_tensor(box)
            size = torch.as_tensor(source_sizes[parent], device=values.device)
            if (values.shape != (4,) or size.shape != (2,) or not torch.isfinite(values).all()
                    or not torch.isfinite(size).all() or (size <= 0).any() or (values[:2] < 0).any()
                    or (values[2:] <= values[:2]).any() or (values[2:] > size).any()):
                raise ValueError('invalid crop box')
        if images.device.type != 'cuda' and self.native_model.autocast:
            raise ValueError('native autocast requires CUDA')
        for image in [images[0, 0], *tile_images]:
            if image.ndim != 3 or image.shape[0] != 3 or min(image.shape[-2:]) <= 0 or any(n % base.patch_size for n in image.shape[-2:]):
                raise ValueError('image dimensions must be positive and patch-aligned')
            if image.device != images.device or not torch.isfinite(image).all():
                raise ValueError('images must share a device and be finite')
        if not torch.isfinite(images).all():
            raise ValueError('images must be finite')
        global_grid = tuple(n // base.patch_size for n in images.shape[-2:])
        local_ropes, frame_ropes = [], []
        for i, image in enumerate(tile_images):
            grid = tuple(n // base.patch_size for n in image.shape[-2:])
            local_ropes.append(base.rope_embed(H=grid[0], W=grid[1]))
            frame_ropes.append(parent_frame_rope(base.rope_embed, global_grid, grid, base.patch_size,
                                                  source_to_global[parents[i]], source_to_tile[i]))
        amp = images.device.type == 'cuda' and self.native_model.autocast
        dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast(device_type=images.device.type, dtype=dtype, enabled=amp):
            patches, _ = base.encode_patch_tokens(images)
            tiles = [base.encode_patch_tokens(image[None, None])[0][:, 0] for image in tile_images]
            special = torch.cat((slice_expand_and_flatten(base.camera_token, 1, frames),
                                 slice_expand_and_flatten(base.register_token, 1, frames)), dim=1)[None]
            global_cache, tile_cache = self._run_attention(base, special, patches, tiles, parents, local_ropes, frame_ropes)
        if not global_cache or global_cache[-1] is None:
            raise ValueError('final layer must be cached')
        with torch.autocast(device_type=images.device.type, enabled=False):
            output = {'camera_and_register_tokens': global_cache[-1][:, :, :17].contiguous()}
            if self.native_model.camera_head is not None:
                output['pose_enc'] = self.native_model.camera_head(global_cache, patch_token_start=17)
            if self.native_model.dense_head is not None:
                output['depth'], output['depth_conf'] = self.native_model.dense_head(global_cache, images=images, patch_token_start=17)
                if decode_tiles:
                    depths, confidences = [], []
                    for i, image in enumerate(tile_images):
                        cache = [entry[i] if entry is not None else None for entry in tile_cache]
                        depth, confidence = self.native_model.dense_head(cache, images=image[None, None], patch_token_start=17)
                        depths.append(depth[0, 0]); confidences.append(confidence[0, 0])
                    output['tile_depth'], output['tile_depth_conf'] = depths, confidences
            if self.native_model.text_alignment_head is not None:
                output.update(self.native_model.text_alignment_head(global_cache, patch_token_start=17))
        output.update(images=images, parent_frame_id=parents, source_to_global=source_to_global, source_to_tile=source_to_tile, crop_boxes=[tuple(float(v) for v in box) for box in crop_boxes])
        return output
