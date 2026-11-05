# StereoHand

StereoHand reconstructs hand motion and metric camera motion from synchronized, calibrated stereo video. A shared Pi3 decode supplies Mask/MANO features, dense matching descriptors, pointmaps and camera initialization. SLAM v1 combines local tracking BA, a global keyframe graph and verified loop closures. The final trajectory places every hand mesh in one world coordinate system.

```mermaid
flowchart LR
    A[Calibrated stereo video] --> B[3 historical + 13 new stereo timestamps]
    B --> P[Shared Pi3: 2N images]
    B --> F[Fast FoundationStereo]
    P --> H[Separate trained Mask and MANO branches]
    F --> H
    P --> M[Dense matching and geometric initialization]
    F --> M
    M --> L[Local rig BA]
    L --> G[Keyframe graph and global BA]
    P --> C[SALAD retrieval and two-eye PnP verification]
    C --> G
    H --> O[Camera-space MANO]
    G --> W[World-space hands]
    O --> R[Sequence beta + SG5]
    R --> W
```

## Install

Use Python 3.10+ on Linux with an NVIDIA GPU. Install a CUDA-compatible PyTorch and torchvision, then:

```bash
git clone https://github.com/cskrren/StereoHand.git
cd StereoHand
pip install numpy==1.26.4
pip install --no-build-isolation chumpy==0.70
pip install -e '.[cuda,test]'
python -m unittest discover -s tests -v
```

Validated runtime: Python 3.11, PyTorch 2.6.0, torchvision 0.21.0, NumPy 1.26.4, OpenCV 4.11.0 and Triton 3.2.0.

Dense matching uses Triton, included with Linux CUDA PyTorch. The model runtime also uses the source trees and assets listed in [ASSETS.md](docs/ASSETS.md). Prepared object-storage datasets require `pip install -e '.[cloud]'`; local image sequences do not.

Local and global rig BA use the fused CUDA backend by default. Install a CUDA toolkit with `nvcc` compatible with PyTorch; the extension builds on first use. Set both `ba_backend` and `local_ba_backend` to `torch` to use the reference GPU solver. See [CUDA acceleration and measured results](docs/CUDA_ACCELERATION.md).

## Reconstruct hands and camera motion

Edit `configs/reconstruct.json` and set the asset root. The example selects the Pi3 Mask 300k and MANO 180k snapshots with the Pi3 matching checkpoint (`pi32`). It preserves the hand backbone's register token and checks compatibility with the matching backbone when loading.

```bash
export STEREOHAND_ASSETS=/path/to/assets
stereohand-reconstruct \
  --config configs/reconstruct.json \
  --output outputs/my_sequence \
  --render
```

Use a fresh output directory. `python -m stereohand.cli` is equivalent to the installed command.

For repeated inference, build a local startup cache once with `python scripts/export_inference_cache.py --config configs/reconstruct.json --output outputs/model_cache`, then run with `--config outputs/model_cache/reconstruct.json`. The cache restores the already verified model without repeating construction, checkpoint overlays and backbone comparisons. Configuration, source assets and code are checked on startup. See [startup cache usage and validation](docs/STARTUP_CACHE.md).

Loop retrieval and PnP coverage verification use the accelerated implementation automatically, with the same candidates, thresholds and geometric checks. See [loop acceleration and validation](docs/LOOP_ACCELERATION.md).

Tracking constructs the required matching factors on demand by default (`matching_build: "lazy"`), preserving BA topology and factor order. Coverage counting defaults to PyTorch; `keyframe_coverage_backend: "cuda"` enables the fused CUDA alternative. See [matching acceleration and validation](docs/MATCHING_ACCELERATION.md).

Tracking inference reuses per-frame stereo measurements across tracking and loop windows with a bounded 512 MiB GPU cache. The example config also skips unused reverse-stereo geometry, shares right-feature alignment between Mask and MANO, and enables exact RoPE CUDA kernels plus FFS CUDA Graph replay. Pi3 still jointly decodes each window. Re-export an existing startup cache once after upgrading. See [tracking inference acceleration](docs/TRACKING_ACCELERATION.md).

Supply a sequence JSON following [sequence.example.json](configs/sequence.example.json): synchronized RGB image paths, timestamps, left/right intrinsics and `T_right_from_left`. The transform maps left-camera coordinates to right-camera coordinates; translations are in meters. Calibration can be shared or overridden per frame. Images must already match the trained 378×518 geometry, with intrinsics adjusted by the same resize/crop. An optional right-eye support mask marks valid pixels after image warping.

Set `mano_left_basis` explicitly: `B` for the EgoPro/EgoStandard/GenHumanEgo preparation used here, or the convention of your own assets/data. Right and left hand slots are always ordered `[right, left]`.

The default window contains three historical keyframes plus thirteen new stereo timestamps, at most 32 images in one joint Pi3 decode. Local BA uses the latest reference and new frames; extra history contributes inference context and global constraints. Loop verification uses an additional joint decode for the retrieved candidates. `loop: false` disables loop retrieval while retaining the keyframe graph and global BA.

## Outputs

| File | Contents |
|---|---|
| `hands_camera.npz` | Final MANO after whole-sequence beta alignment and SG5, in the left image camera |
| `hands_world.npz` | The same hand geometry transformed by the final globally optimized camera trajectory |
| `hands_camera_raw.npz`, `hands_world_raw.npz` | Original network hand predictions before refinement |
| `POSTPROCESS.json` | Shape alignment and SG5 settings and timing |
| `trajectory.npz`, `estimated.tum` | Metric camera-to-world poses and timestamps |
| `keyframes.json`, `windows.jsonl`, `global.jsonl` | Keyframe selection and local/global optimization receipts |
| `protocol.json`, `SUCCESS.json` | Effective settings and completed-run statistics |
| `preview/index.html`, `preview/overlay.mp4` | Calibrated stereo mesh overlays, when `--render` is enabled |

The first left camera anchors the world frame. Hands are exported from their first inference window; later camera BA updates are applied to **all** saved hands at final export. Validity requires both a valid crop and predicted mask presence. The SLAM factors use background motion filtering; hand-mask rejection in BA remains disabled in v1. There is no Gaussian-splatting mapper.

## Hand refinement

The default refinement follows the shape and smoothing steps of [InfiniHand](https://github.com/infinihand/InfiniHand): one robust beta vector per hand over the whole sequence, followed by SG5 smoothing of wrist translation and MANO rotations. Joint-LSP is not part of this pipeline. Camera poses remain fixed. Set `hand_refinement: false` to export raw hands only.

To refine an existing raw reconstruction:

```bash
python -m stereohand.refinement.cli \
  --config configs/reconstruct.json \
  --prediction outputs/my_sequence \
  --output outputs/my_sequence_refined
```

Add `--ablation` to export raw, beta-only, SG5-only and beta+SG5. These operations use the whole clip; they are offline. See [POSTPROCESS.md](docs/POSTPROCESS.md) and the [quantitative/visual comparison helper](docs/EVALUATION.md).

## Validation

The complete 150-frame EgoPro regression reproduces SLAM v1 at 1.7229 cm Sim(3) ATE and 1.8089 cm SE(3) ATE. The online motion-mask mode scores 1.7219 / 1.8018 cm on the same scene. See [validation settings and receipts](docs/VALIDATION.md).

## Implementation

- `stereohand/model.py`, `backbones.py`, `fusion.py`: stereo feature fusion and trained hand branches.
- `stereohand/reconstruction.py`: the unified reconstruction loop.
- `stereohand/slam/`: dense matching, rig BA, keyframe graph and loop closure.
- `stereohand/hand_results.py`: final-trajectory MANO export.
- `stereohand/refinement/`: optional offline hand refinement.
- `vendor/infinihand/`: hand-model and training components used by StereoHand.

Training remains available through `python -m stereohand.train --help`; the unified reconstruction entry point is independent of a training run. Source attribution is listed in [NOTICE.md](NOTICE.md).
