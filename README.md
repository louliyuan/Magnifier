# Magnifier

**Magnifier: A Feed-Forward Framework for Real-World Ultra-High-Resolution 3D Reconstruction**

**[Project Page](https://louliyuan.github.io/Magnifier/)** · **[GitHub Repository](https://github.com/louliyuan/Magnifier)**

Official PyTorch implementation of **Magnifier**, a feed-forward framework for
real-world ultra-high-resolution 3D reconstruction built on
[VGGT-Ω](https://github.com/facebookresearch/vggt-omega). It implements the
two-stage pipeline with Tile-Wise Alternating Attention (`19G5R` TWAA):
Stage-1 Attention LoRA (`r=8, alpha=8`) and Stage-2 CameraHead fine-tuning
with DenseHead frozen.

- **Stage 1.** Tile-Wise Alternating Attention (TWAA) uses DINOv3-encoded image
  and tile tokens. Each round performs intra-image attention on the camera,
  register, and tile tokens, then cross-view attention. Global-image patch
  tokens enter at the cross-view stage. In 19 Global blocks, all token types
  interact; in the five native Register blocks (zero-based indices
  `2, 6, 9, 14, 20`), only the camera and register tokens interact across
  views. Attention LoRA optimizes only the `qkv` and `proj` adapters
  (`r=8`, `α=8`). The base network and both prediction heads are frozen.
- **Stage 2.** Fine-tune the original CameraHead with the Stage-1 weights
  frozen. DenseHead remains frozen in both stages.

## Installation

Use Python 3.10+ (CPU tests verified on 3.12) and matching PyTorch and torchvision builds. Use a CUDA-enabled
PyTorch build on a GPU machine. From the repository root:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Checkpoints

No checkpoints, training data, or evaluation ground truth are distributed here.

| Local path (example) | Source |
| --- | --- |
| `checkpoints/vggt_omega_1b_512.pt` | Download the original VGGT-Ω 1B 512 checkpoint via the [upstream instructions](https://github.com/facebookresearch/vggt-omega#pretrained-models). The base state dict is loaded strictly. |
| `outputs/stage1/adapter_final.pt` | Produce with the Stage-1 command below; adapter metadata is bound to the base checkpoint. |
| `outputs/stage2/camera_head_step_008000.pt` | Produce with the Stage-2 command below; use the matching Stage-1 adapter. |

## Quick start

Pass the RGB views in the intended order. The model reconstructs the views
jointly. Omit `--camera-checkpoint` to use the frozen original CameraHead
with the Stage-1 adapter.

```bash
python -m scripts.infer \
  --images images/view_001.jpg images/view_002.jpg \
  --base-checkpoint checkpoints/vggt_omega_1b_512.pt \
  --adapter-checkpoint outputs/stage1/adapter_final.pt \
  --camera-checkpoint outputs/stage2/camera_head_step_008000.pt \
  --output-dir outputs/example \
  --export-ply --save-points
```

The CLI accepts ordinary 4K, 6K, 14K, and 20K RGB imagery; normalize EXIF
orientation before use. It uses adaptive overlapping tiles, and edge-weighted
depth blending maps tile predictions back to each original image grid. The
output directory must be new. It contains original-grid float32 camera-z
depths (`depth_0000.npy`, …; 0 denotes uncovered pixels),
`intrinsics.npy` in the original image pixel grid, OpenCV world-to-camera
`extrinsics_w2c.npy`, and `prediction.json`. Use `--export-ply` for
`point_cloud.ply` and optionally `--save-points` for its sampled XYZ array.
The default point stride is 8 pixels. Units are the model's reconstruction
units, not automatically metres.

Inference capacity depends on the number of views and tiles, not just the
source image dimensions. The Global blocks see the joint sequence, so large
tile grids can exhaust GPU memory. Run fewer views or adjust
`--tile-resolution` or `--max-source-to-model-scale` if needed; these
change the input configuration. CPU mode is useful for small tests, not
recommended for UHR inference.

## Training

Supply ordered, calibrated, two-view records described in
[Stage 1 data preparation and training](docs/stage1.md).
The same manifest format is used by both phases. Select train/dev/test
scenes before building the manifests to avoid split leakage.

```bash
python -m training.train_stage1 \
  --base-checkpoint checkpoints/vggt_omega_1b_512.pt \
  --manifest data/train/manifest.json \
  --output-dir outputs/stage1 \
  --steps 2000

python -m training.train_stage2 \
  --base-checkpoint checkpoints/vggt_omega_1b_512.pt \
  --adapter-checkpoint outputs/stage1/adapter_final.pt \
  --manifest data/train/manifest.json \
  --output-dir outputs/stage2 \
  --steps 8000
```

The Stage-1 command above defaults to 2,000 updates. See
[Stage 2](docs/stage2.md) for CameraHead fine-tuning, checkpoint format, and
resume options.

## Evaluation

The manifest-driven evaluator supports ETH3D, Booster, and Middlebury 2014.
It reads registered predictions and ground truth from user-provided arrays,
keeps the evaluator independent of GPU inference, and reports depth, pose,
and point metrics as requested by the manifest.

```bash
python -m eval.evaluate \
  --manifest data/eth3d/evaluation.json \
  --tasks depth pose pointmap \
  --output outputs/eth3d_metrics.json
```

See [evaluation protocol](docs/evaluation.md) for metric definitions, camera
conventions, disparity conversion requirements, and manifest examples.
Ensure dataset splits, valid pixel masks, and alignment settings match the
manifest protocol for reproducible comparisons.

## CPU checks

```bash
python -m pip install -e '.[test]'
CUDA_VISIBLE_DEVICES="" python -m pytest -q
```


## License

This implementation retains the upstream VGGT-Ω
[FAIR Noncommercial Research License](LICENSE). It is a noncommercial
research release, not a permissively licensed redistribution. Obtain
pretrained weights and benchmark data under their respective terms.
