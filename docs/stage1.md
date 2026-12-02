# Stage 1: TWAA Attention-LoRA Training

Stage 1 freezes DINOv3/the VGGT-Ω backbone, CameraHead, and DenseHead. It trains only the `A` and `B` tensors attached to the `qkv` and `proj` projections in the 19 Global + 5 Register TWAA backbone. The release loader creates these adapters with rank 8 and alpha 8.

## Data contract

The JSON manifest is relative-path based and may be moved with its sample directory:

```json
{
  "version": 1,
  "samples": [
    {"id": "scene/frame000-frame001", "path": "samples/000000.pt"}
  ]
}
```

Each `.pt` file is saved with `torch.save({"batch": batch, "sample": sample}, path)`. `batch` contains global supervision:

- `images`: `(1, 2, 3, H, W)` float tensor
- `depths`, `point_masks`: `(1, 2, H, W)`; mask is boolean
- `world_points`: `(1, 2, H, W, 3)`
- `intrinsics`, `extrinsics`: `(1, 2, 3, 3)` and `(1, 2, 3, 4)`
- `depth_train_mask`, `valid_seq_mask`, `is_synthetic`: `(1,)` boolean tensors

`sample` contains tile routing and tile depth supervision:

- `tile_images`: `(T, 3, h, w)`
- `parent_frame_id`: `(T,)` int64
- `source_to_global`, `source_to_tile`: `(2, 3, 3)` and `(T, 3, 3)`
- `crop_boxes`, `source_sizes`: `(T, 4)` and `(2, 2)`
- `tile_depth`, `tile_valid_mask`: `(T, h, w)`; mask is boolean

Every update consumes exactly two manifest records in order. Thus the default 2,000-update run needs at least 4,000 entries. One tile per parent is selected deterministically by maximum valid depth support.

Create one record from two RGB images, aligned metric-depth arrays, masks, intrinsics, and world-to-camera extrinsics:

```bash
python -m training.data.prepare \
  --images view0.jpg view1.jpg \
  --depths view0_depth.npy view1_depth.npy \
  --masks view0_valid.npy view1_valid.npy \
  --intrinsics view0_K.npy view1_K.npy \
  --extrinsics view0_w2c.npy view1_w2c.npy \
  --output train/samples/000000.pt
```

The converter applies principal-point cropping and fixed 2×2, 40%-overlap, 512-pixel balanced tile preparation. Specify only training split records in the training manifest.

## Command

```bash
python -m training.train_stage1 \
  --base-checkpoint /path/to/vggt_omega_1b_512.pt \
  --manifest /path/to/train/manifest.json \
  --output-dir outputs/stage1 \
  --device cuda \
  --steps 2000
```

Resume with the full training checkpoint (not the plain final adapter):

```bash
python -m training.train_stage1 \
  --base-checkpoint /path/to/vggt_omega_1b_512.pt \
  --manifest /path/to/train/manifest.json \
  --output-dir outputs/stage1 \
  --resume outputs/stage1/checkpoints/stage1_step_001000.pt
```

## Optimization setup

Stage 1 trains with AdamW (`lr=1e-4`, `betas=(0.9,0.999)`, `eps=1e-8`, zero weight decay), a 10-update linear warmup, gradient clipping at 1.0, and two microbatches per update. Camera and global depth losses use weight 5; tile depth uses weight 1. Default checkpoints are saved at 200, 500, 1000, 1500, and 2000 updates.

The cross-view backbone uses the `19G5R` TWAA schedule, where the five register blocks (`layers 2, 6, 9, 14, 20`) operate on special tokens only while the remaining 19 global blocks attend over full tokens.
