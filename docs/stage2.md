# Stage 2: CameraHead fine-tuning

Stage 2 loads the Stage-1 Attention LoRA adapter, freezes the complete model,
and enables gradients only for the original VGGT-Omega `camera_head`. The image
encoder, transformer backbone, Attention LoRA adapters, and `dense_head` remain
frozen.

The manifest format is shared with Stage 1:

```json
{"version": 1, "samples": [{"id": "pair-0001", "path": "records/pair-0001.pt"}]}
```

Each `.pt` record contains `batch` and `sample` mappings produced by the release
data preparation code.

```bash
python -m training.train_stage2 \
  --base-checkpoint checkpoints/vggt_omega.pt \
  --adapter-checkpoint checkpoints/magnifier_stage1.pt \
  --manifest data/train_manifest.json \
  --output-dir outputs/stage2 \
  --steps 8000
```

Stage 2 trains with AdamW (`lr=1e-5`, zero weight decay), gradient clipping at
`1.0`, and the camera-only multitask loss defined by `camera_loss_recipe()`.

## Checkpoint interface

A Stage-2 checkpoint has this portable top-level layout:

```text
format_version: 1
stage: "stage2_camera_head"
camera_head: <original CameraHead state_dict>
optimizer: <AdamW state_dict>
completed_steps: <int>
data_step: <int>
config: <training metadata, including base_identity and adapter_identity SHA256>
```

For inference, pass the checkpoint directly as `camera_checkpoint`:

```python
native, wrapper = load_model(
    base_checkpoint="checkpoints/vggt_omega.pt",
    adapter_checkpoint="checkpoints/magnifier_stage1.pt",
    camera_checkpoint="outputs/stage2/camera_head_step_008000.pt",
    device="cuda",
)
```
