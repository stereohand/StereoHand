# Inference

Use `stereohand-reconstruct` (or `python -m stereohand.cli`) for the complete
calibrated stereo pipeline: Mask/MANO and Pi3 descriptors, local rig BA,
global core/auxiliary keyframe optimization, and camera/world-space export.
`python -m stereohand.infer` is a hand-only checkpoint debugging utility for
prepared dataset batches; it does not estimate or export a world trajectory.

## Sequence format

Follow [the example manifest](../configs/sequence.example.json). Each timestamp
has synchronized left/right image paths. Paths are relative to the manifest.
Provide intrinsics for both eyes and a nonzero `T_right_from_left` in meters;
the transform maps left-camera coordinates to right-camera coordinates.
The stock heads expect `378 × 518` (height × width) per eye. Apply any
rectification, crop, or resize consistently to RGB and calibration before
inference. This CLI reads paired images, not raw videos.

```bash
export STEREOHAND_ASSETS=/path/to/assets
stereohand-reconstruct --config configs/reconstruct.json \
  --sequence /path/to/sequence.json --check-sequence

stereohand-reconstruct --config configs/reconstruct.json \
  --sequence /path/to/sequence.json --output outputs/my_sequence --render
```

The first command checks the full timestamp and calibration metadata plus the
first decoded pair without loading weights. The second needs a fresh output
directory and the GPU dependencies in [Model assets](ASSETS.md). Use the runtime
versions listed in the README; the CUDA RoPE path requires Triton. For browser
overlay videos, install FFmpeg with its H.264 encoder. The manifest
override does not change the model configuration. Omit `--sequence` to use the
adapter and manifest already in the config. Inference consumes no GT boxes,
hand joints, or camera trajectories.

## Checkpoints

- `configs/reconstruct.json`: v0.2 temporal MANO 85k / Mask 30k + Pi3
  `pi32` matching. `configs/reconstruct.non_temporal.json` uses the earlier
  MANO 180k / Mask 300k branches.
- [Joint bundle](https://huggingface.co/cskrren/StereoHand)
  `stereohand_pi3_mano110k_mask40k_matching_pi32.pt`: MANO 110k /
  Mask 40k + Pi3 `pi32`. Download the complete file (12.04 GB) and allow
  extra disk space for the exported branch files. Unpacking generates a
  configuration using the bundle's recorded branch steps:

  ```bash
  stereohand-unpack /path/to/stereohand_pi3_mano110k_mask40k_matching_pi32.pt \
    --config configs/reconstruct.json --output outputs/unpacked_weights

  stereohand-reconstruct --config outputs/unpacked_weights/reconstruct.json \
    --sequence /path/to/sequence.json --output outputs/my_sequence
  ```

  The utility exports separate complete branch states compatible with the
  existing strict loader. External backbone, MANO and retrieval assets are
  still required.
- The later 150-sequence SG9/SG13 study used MANO 110k / Mask 75k + Pi3
  `pi32` with its own refinement variant. The Mask 40k bundle is not that
  experiment's checkpoint. The Mask 75k run used a training mixture that
  included the later evaluation cohort. Do not treat this protocol as an
  independent test of that snapshot.

The paper counts two retrieved keyframes separately from the reference:
`1 reference + 2 historical + 13 new`. The code's `n_his: 3` includes
the current reference, so the default still processes at most 16 stereo pairs.
The default reconstruction uses beta+SG5
postprocessing. It writes left-camera and world-space MANO, calibrated
camera-to-world poses, and the effective run protocol. The first left camera
anchors the world frame. See the [README output list](../README.md#outputs)
for file names.
