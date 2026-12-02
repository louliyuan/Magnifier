# Evaluation

The evaluator is intentionally independent of the model and GPU. Run inference first,
save numeric arrays, then describe the prediction/ground-truth pairs in one JSON
manifest. All paths in a manifest are relative to that manifest; absolute paths and
`..` escapes are rejected.

```bash
python -m eval.evaluate \
  --manifest path/to/manifest.json \
  --tasks depth pose pointmap \
  --output results/metrics.json
```

## Manifest format

```json
{
  "schema_version": 1,
  "dataset": "ETH3D",
  "scenes": [
    {
      "name": "courtyard",
      "depth": {
        "prediction": ["pred/courtyard/000.npy", "pred/courtyard/001.npy"],
        "target": ["gt/courtyard/000.npy", "gt/courtyard/001.npy"],
        "mask": ["gt/courtyard/000_mask.npy", "gt/courtyard/001_mask.npy"],
        "alignment": "affine",
        "min_depth": 0.1,
        "max_depth": 100.0,
        "min_valid_pixels": 10
      },
      "pose": {
        "prediction": "pred/courtyard/extrinsics_w2c.npy",
        "target": "gt/courtyard/extrinsics_w2c.npy",
        "convention": "world_to_camera"
      },
      "pointmap": {
        "prediction": "pred/courtyard/points.npy",
        "target": "gt/courtyard/points.npy",
        "target_mask": "gt/courtyard/points_mask.npy",
        "alignment": "none"
      }
    }
  ]
}
```

Depth may be one stacked `[N,H,W]` `.npy`/`.npz` array or a list of per-frame
`[H,W]` arrays. Lists are recommended for native-resolution images with different
sizes. A `.npz` reference with multiple arrays uses
`{"path": "values.npz", "key": "depth"}`. Pose is `[N,3,4]` or `[N,4,4]`.
Point maps may be `[N,H,W,3]`, `[H,W,3]`, or an unstructured `[P,3]` array.

## Metrics and alignment

- **Depth:** AbsRel, RMSE, and delta1 (`max(pred/gt, gt/pred) < 1.25`). Metrics
  are computed per frame and then averaged. `alignment` is `none`, median `scale`,
  or robust median scale-and-shift `affine` alignment (scale-free evaluation).
  The report records each scene's alignment and
  valid range through its manifest-derived results; do not compare runs that use
  different choices.
- **Camera pose:** all unordered view pairs inside each scene are evaluated from
  world-to-camera extrinsics. Pair error is the maximum of relative rotation error
  and sign-invariant relative translation-direction error. AUC@3 and AUC@30 use
  one-degree histogram integration. Scene pairs are pooled for the
  aggregate AUC.
- **Point map:** Acc. is mean nearest-neighbor distance from prediction to GT;
  Comp. is the reverse. Distances use the GT coordinate unit. `none` requires both
  clouds already share a coordinate frame. `paired_sim3` estimates one Sim(3) from
  corresponding points and is valid only when prediction and GT have identical
  point ordering (for example, pixel-aligned point maps); it is not ICP. SciPy's
  `cKDTree` is used when installed, with an exact chunked NumPy fallback.

To create a point map from an exported depth map, unproject each valid pixel with
the **same intrinsics used for that depth prediction**, then transform it with the
matching world-to-camera pose. Store XYZ as `.npy`; RGB PLY is an inference artifact,
not the numeric interchange format used by this evaluator.

## Dataset conventions

Specify scenes, frames, masks, units, crops, and alignment explicitly in the
manifest so evaluations are self-contained and reproducible.

- **ETH3D:** provide image-aligned metric depth derived from the benchmark reference
  geometry and its valid-pixel mask. Pose AUC is reported only when GT camera
  extrinsics for the selected frames are provided.
- **Booster:** convert released disparity to metric depth using the released camera
  calibration before creating the manifest. Preserve invalid/occluded pixels in an
  explicit mask.
- **Middlebury 2014:** likewise convert disparity with the scene calibration and use
  the benchmark validity mask. Do not treat disparity values as metric depth.

Include a `pose` section for Booster or Middlebury only when independently
sourced GT extrinsics are available.
