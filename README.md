# StereoHand

StereoHand reconstructs metric camera motion and world-space hand motion from calibrated stereo video. A shared Pi3 backbone supplies hand features, dense matching descriptors, pointmaps and camera initialization. Fast FoundationStereo provides stereo geometry for the hand branches. Local rig BA and a core/auxiliary keyframe graph refine the camera trajectory; the final poses place every MANO mesh in a common world frame.

![StereoHand pipeline](assets/pipeline.png)

**2026-11-09 · v0.2:** integrates core/auxiliary VSLAM, temporal Mask/MANO fine-tuning and CUDA beta+SG5 hand refinement. The default matching radius/dilation is **3/1**. A full tracking window uses **1 reference + 2 retrieved historical + 13 new stereo pairs**. The pipeline has no GS mapper.

| Workflow | Entry point | Guide |
|---|---|---|
| Full stereo inference | `stereohand-reconstruct` | [Inference and checkpoints](docs/INFERENCE.md) |
| Mask / MANO training | `stereohand-train` or `torchrun -m stereohand.train` | [Training and data](docs/TRAINING.md) |
| Joint checkpoint setup | `stereohand-unpack` | [Checkpoint selection](docs/INFERENCE.md#checkpoints) |

## Installation

Use Python 3.10+ on Linux with an NVIDIA GPU and a CUDA toolkit compatible with PyTorch. Install PyTorch and torchvision, then:

```bash
git clone https://github.com/stereohand/StereoHand.git
cd StereoHand
pip install numpy==1.26.4
pip install --no-build-isolation chumpy==0.70
pip install -e '.[cuda,test]'
```

The validated runtime uses Python 3.11, PyTorch 2.6.0, torchvision 0.21.0, NumPy 1.26.4, OpenCV 4.11.0 and Triton 3.2.0. CUDA matching and BA extensions build on first use. External sources and weights are listed in [Model assets](docs/ASSETS.md). Prepared object-storage datasets additionally use `pip install -e '.[cloud]'`.

## Reconstruction

Set the asset root and supply your calibrated stereo sequence JSON:

```bash
export STEREOHAND_ASSETS=/path/to/assets
stereohand-reconstruct \
  --config configs/reconstruct.json \
  --sequence /path/to/sequence.json \
  --output outputs/my_sequence \
  --render
```

Use a fresh output directory. `python -m stereohand.cli` is the equivalent module entry point.

The default config selects temporal **MANO 85k / Mask 30k** snapshots, fine-tuned from **MANO 180k / Mask 300k**, and the **Pi3 matching `pi32`** checkpoint. `configs/reconstruct.non_temporal.json` selects the preceding hand checkpoints with the same VSLAM settings. Step counts for the temporal snapshots start at the beginning of fine-tuning. The shared Pi3 inference retains the hand backbone's register token.

For local images, follow [sequence.example.json](configs/sequence.example.json): RGB image paths, timestamps, left/right intrinsics and `T_right_from_left`. The transform maps left-camera coordinates into right-camera coordinates, in meters. Inputs use **378×518 per eye**; apply the same resize/crop to intrinsics. Set `mano_left_basis` to match the data and MANO assets (`B` for the prepared EgoPro/EgoStandard/GenHumanEgo data). Hand slots are `[right, left]`.

### Tracking and global optimization

The window contains the current core frame, SALAD Top-2 historical cores and up to thirteen new stereo timestamps: at most **32 images** in one shared tracking decode. Matching builds left-temporal, right-temporal and within-frame stereo factors. The calibrated rig baseline supplies metric initialization. Local BA optimizes the tracking window; global BA optimizes retained core and auxiliary keyframes and propagates corrections to ordinary frames.

Core retrieval uses an **additional Pi3 geometry decode**, followed by two-eye PnP and rig checks before adding graph constraints. `loop: false` disables the legacy independent detector; core SALAD retrieval remains enabled with `keyframe_topology: core_aux`. See [Core and auxiliary keyframes](docs/CORE_AUX_KEYFRAMES.md).

The runtime uses stereo and image-encoder caches, shared feature alignment, CUDA RoPE, FFS CUDA Graph replay, lazy factor construction and fused rig BA. Matching uses an adapted MASt3R-SLAM CUDA search with FP16 coordinate selection and FP32 scoring. `matching_radius` / `matching_dilation` are scoped to each reconstruction. See [tracking acceleration](docs/TRACKING_ACCELERATION.md), [BA](docs/CUDA_ACCELERATION.md) and [matching](docs/MAST3R_MATCHING.md).

### BF16 hand-image encoder

Set `model.tracking_acceleration.hand_encoder_precision` to `"bf16"` in your reconstruction config to accelerate the WiLoR hand-image encoder. Omit the option or set `"fp32"` to use the original precision.

The encoder returns FP32 features to hand fusion and MANO regression. Mask prediction, camera geometry, BA, checkpoint weights, and the existing Pi3/FFS precision settings are unchanged. The option applies to both strict checkpoint loading and inference-cache loading; effective precision and encoder call counts are recorded in runtime statistics.

On an A800, fixed N=8/16 stereo windows from EgoPro, EgoStandard and GenHumanEgo ran **1.21–1.23× faster** with this option. With MANO 105k / Mask 40k snapshots, the largest increase in camera-space MPJPE across these six windows was **0.0144 mm**, with identical hand validity and masks. These are warm network-forward measurements (three repeats), excluding loading, BA and export; continuous-sequence validation is separate. The checkpoint paths in the example configs remain unchanged.

### Hand refinement

The default offline refinement fixes one robust beta vector per hand, applies SG5 to wrist translation and SO(3) pose, and re-decodes MANO. `hand_refinement_backend: "auto"` uses CUDA when available; `"cpu"` selects the reference implementation. `hand_refinement: false` exports raw predictions. Camera poses are unchanged by hand refinement.

Only the beta, SG5 and MANO decoding subset of [InfiniHand GPU postprocessing](https://github.com/infinihand/InfiniHand/blob/37e0a7d2c30f5fdda16af11bce67759c3b4b8f62/docs/GPU_POSTPROCESS.md) is included. Joint-LSP, depth-grid search and mask rasterization are outside this inference pipeline. See [GPU refinement](docs/GPU_POSTPROCESS.md) for timing and parity checks.

```bash
python -m stereohand.refinement.cli \
  --config configs/reconstruct.json \
  --prediction outputs/my_sequence \
  --output outputs/my_sequence_refined
```

Add `--ablation` for beta-only, SG5-only and combined outputs. Both beta alignment and centered SG5 use the complete clip.

## Outputs

| File | Contents |
|---|---|
| `hands_camera.npz`, `hands_world.npz` | Refined MANO in the left camera and final world coordinate systems |
| `hands_camera_raw.npz`, `hands_world_raw.npz` | Original network predictions before refinement |
| `trajectory.npz`, `estimated.tum` | Metric camera-to-world poses and timestamps |
| `core_keyframes.json`, `auxiliary_keyframes.json`, `graph_edges.json` | Retained graph nodes and constraints |
| `windows.jsonl`, `core_retrieval.jsonl`, `global.jsonl` | Tracking, retrieval verification and BA records |
| `POSTPROCESS.json` | Refinement backend, settings and timing |
| `protocol.json`, `SUCCESS.json` | Effective configuration and completed-run statistics |
| `preview/index.html`, `preview/overlay.mp4` | Stereo mesh overlays generated with `--render` |

The first left camera anchors the world frame. Final BA corrections update all saved world-space hands. Tracking uses matching-derived motion filtering; hand-mask rejection in BA is disabled in this version.

## Temporal hand training

Mask and MANO branches train separately. MANO adds beta, wrist velocity/acceleration, relative-joint velocity and SO(3) losses. The mask branch adds detached surface-warp consistency to BCE/Dice. Training uses GT hand geometry and camera poses where available; reconstruction uses predicted masks and boxes.

Portable stage configurations, calibrated coefficients and launch commands are in [Temporal training](docs/TEMPORAL_TRAINING.md). Install training dependencies with `pip install -e '.[training,cloud]'`.

## Evaluation

On the fixed **150-frame EgoPro Align Chairs** sequence, both hand checkpoint sets use the same Matching 3/1, 3+13 window and camera trajectory:

| Hand checkpoints | Camera MPJPE ↓ | World MPJPE ↓ | World acceleration error ↓ | SE(3) ATE RMSE ↓ |
|---|---:|---:|---:|---:|
| Non-temporal, raw | 13.93 mm | 27.81 mm | 2.068 m/s² | 1.613 cm |
| Temporal, raw | **12.43 mm** | **27.13 mm** | **1.823 m/s²** | 1.613 cm |
| Non-temporal, beta+SG5 | 13.88 mm | 27.90 mm | 1.805 m/s² | 1.613 cm |
| Temporal, beta+SG5 | **12.40 mm** | **27.20 mm** | **1.731 m/s²** | 1.613 cm |

These are measurements on one 150-frame scene with 247 GT-valid hand instances and 235 acceleration triples. Temporal training improves the means here; raw per-hand P95 MPJPE increases from 39.15 to 41.98 mm, so the improvement is not uniform across frames. See [v0.2 validation](docs/RELEASE_V02.md) and [evaluation tools](docs/EVALUATION.md).

## Code layout

- `stereohand/model.py`, `backbones.py`, `fusion.py`: shared features and hand branches.
- `stereohand/reconstruction.py`, `slam/`: stereo tracking, dense factors and BA graph.
- `stereohand/refinement/`, `hand_results.py`: offline refinement and final-trajectory export.
- `stereohand/temporal*.py`: temporal training losses and correspondence targets.
- `vendor/infinihand/`: hand-model and trainer components.

See [Source attribution](NOTICE.md). The pipeline image was generated through the image API and checked against these code paths; its prompts are recorded in [PIPELINE_FIGURE.md](docs/PIPELINE_FIGURE.md).
