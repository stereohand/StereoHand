# StereoHand: Geometry-Aware Hand Motion Reconstruction from Egocentric Stereo Videos

[![Paper](https://img.shields.io/badge/arXiv-2611.36203-B31B1B?logo=arxiv)](https://arxiv.org/abs/2611.36203)
[![Project Website](https://img.shields.io/badge/StereoHand-Website-4CAF50?logo=googlechrome&logoColor=white)](https://stereohand.github.io/)
[![Model](https://img.shields.io/badge/Hugging_Face-Model-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/cskrren/StereoHand)
[![Demo](https://img.shields.io/badge/Video-Demo-547354)](https://stereohand.github.io/#demo)

Kerui Ren, Linning Xu, Tenghui Wang, Weipeng Zhong, Kaiwen Song, Mulin Yu<sup>†</sup>, Tao Lu<sup>†</sup>, Bo Dai

## Pipeline

StereoHand reconstructs metric hand motion and camera trajectories from synchronized stereo video. The hand branches fuse Pi3 and Fast FoundationStereo features for hand localization and MANO reconstruction. Pi3 dense matching constrains stereo-temporal bundle adjustment, and the refined trajectory places the predicted hands in a shared world frame.

![StereoHand Figure 2. The full pipeline, stereo SLAM, and stereo hand reconstruction.](assets/pipeline.png)

- **Training:** fit the Mask and MANO branches separately on calibrated clips of 8–16 stereo pairs. A separately trained Pi3 matching checkpoint supplies dense correspondences.
- **Inference:** predict hands and matches, track the stereo rig with local bundle adjustment, refine the keyframe graph globally, and export camera-space and world-space hands. A full window contains one reference, two retrieved historical, and thirteen new stereo pairs.

The main modules are `dataloader.py` (stereo training data), `model.py` (stereo hand heads), `losses.py` (hand training objectives), `train.py` (training), and `infer.py` (full sequence inference). The command-line tools also run via `python -m stereohand.train` and `python -m stereohand.infer`.

## Environment setup

Use Linux, Python 3.11, an NVIDIA GPU, and a CUDA-compatible PyTorch installation. The CUDA extensions require a compatible CUDA toolkit and C++ compiler. The validated environment used PyTorch 2.6.0, torchvision 0.21.0, Triton 3.2.0, and OpenCV 4.11.0.

```bash
git clone https://github.com/stereohand/StereoHand.git
cd StereoHand
conda create -n stereohand python=3.11 -y
conda activate stereohand
# Install PyTorch 2.6.0 and torchvision 0.21.0 for your CUDA environment first.
python -m pip install numpy==1.26.4
python -m pip install --no-build-isolation chumpy==0.70
python -m pip install -e '.[cuda]'
```

Set `STEREOHAND_ASSETS` to your asset directory. Edit the paths in [reconstruct.json](configs/reconstruct.json) to point to the Pi3 and Fast FoundationStereo source trees and base weights, the WiLoR source, model config and weights, the licensed MANO assets under WiLoR's `mano_data/`, the LingBot-Map source, and DINOv2/SALAD retrieval assets. Use trusted checkpoints. For prepared object-storage datasets, also install `pip install -e '.[cloud]'`.

## Inference

### Checkpoints

Download [stereohand_v1.pt](https://huggingface.co/cskrren/StereoHand/resolve/main/stereohand_v1.pt) and unpack the three branches.

```bash
export STEREOHAND_ASSETS=/path/to/assets
stereohand-unpack /path/to/stereohand_v1.pt \
  --config configs/reconstruct.json \
  --output outputs/unpacked_weights
```

This writes a reconstruction config and three complete branch files. The joint bundle does not replace the external runtime source trees, licensed MANO assets, or retrieval assets.

### Prepared datasets

For EgoPro, EgoStandard, or GenHumanEgo, set the `sequence` block in the reconstruction config and omit `--sequence` on the command line. Use `egopro`, `egostandard`, or `genhumanego` as the dataset name.

```json
{
  "sequence": {
    "adapter": "prepared",
    "dataset": "egopro",
    "manifest": "/path/to/egopro.json",
    "scene": "scene_name",
    "storage_config": "/path/to/rclone.conf",
    "mano_left_basis": "B"
  }
}
```

EgoPro and EgoStandard use the prepared stereo metadata. GenHumanEgo is inference-only. Its scene entries specify camera2 (`prefix`), camera3 (`right_prefix`), and the left `frame_count`. Inference keeps unique timestamp pairs within 2 ms and preserves their original frame IDs.

### Local inputs and calibration

Prepare a [stereo sequence manifest](configs/sequence.example.json) with image paths, synchronized timestamps, both cameras' intrinsics, and `T_right_from_left` in meters. Images must be `378 × 518` (height × width) per eye; apply the same image transform to intrinsics. The command reads paired images, not raw video, and does not use ground-truth hands or poses.

```bash
stereohand-reconstruct \
  --config outputs/unpacked_weights/reconstruct.json \
  --sequence /path/to/sequence.json --check-sequence

stereohand-reconstruct \
  --config outputs/unpacked_weights/reconstruct.json \
  --sequence /path/to/sequence.json \
  --output outputs/my_sequence --render
```

Use a fresh output directory. By default, offline refinement aligns one robust beta vector per hand across the sequence and applies SG13 to wrist positions and joint rotations using recorded timestamps. Short valid segments use the largest available odd window. Camera poses are unchanged. Set `hand_refinement: false` for raw predictions, or set `hand_refinement_window_frames` to an odd number to override the window. Install FFmpeg for browser-friendly overlay video export.

### Outputs

| File | Contents |
|---|---|
| `hands_camera.npz`, `hands_world.npz` | MANO in the left-camera and world coordinate systems |
| `hands_camera_raw.npz`, `hands_world_raw.npz` | Hand predictions before offline refinement |
| `trajectory.npz`, `estimated.tum` | Metric camera-to-world poses and timestamps |
| `protocol.json`, `SUCCESS.json` | Effective configuration and completion statistics |
| `preview/index.html`, `preview/overlay.mp4` | Calibrated overlays with `--render` |

The first left camera anchors the world frame. Final BA poses are used for the exported world-space hands.

## Training

Mask and MANO use separate training configs. The paper settings are 300k steps per hand branch, global batch 32, and 8–16 synchronized stereo pairs. Matching is trained separately (200k steps, global batch 64); the matching trainer is not included in this repository.

```bash
python -m pip install -e '.[training,cloud]'

stereohand-prepare-training \
  --assets /path/to/assets --data /path/to/manifests \
  --storage-config /path/to/rclone.conf \
  --global-batch-size 32 --batch-size-per-gpu 2 \
  --output outputs/train_temporal

stage=mask  # or mano
torchrun --standalone --nproc_per_node=16 -m stereohand.train \
  --config "outputs/train_temporal/${stage}.yaml" \
  --stereo-config "outputs/train_temporal/${stage}.json"
```

The example uses one node with 16 GPUs. The training manifest directory contains only `egopro.json` and `egostandard.json` with paired frames, calibration, and hand annotations; this is not the local inference manifest format. Run `stereohand-train` with the same two config arguments and `--check-config` to validate local paths before launch. Temporal fine-tuning initializes each branch from its matching initial model and trained delta with a fresh optimizer.

The training configs reference `vendor/infinihand/training` for the shared trainer and data components, and `frontend_checkpoint` for compatible hand-module initialization. StereoHand uses its own Pi3/FFS backbone, stereo fusion and SLAM. Full reconstruction loads the StereoHand branch checkpoints and does not require that InfiniHand initialization checkpoint.

## Acknowledgements

StereoHand builds on components from [M³](https://github.com/InternRobotics/M3), [InfiniHand](https://github.com/infinihand/InfiniHand), [Pi3](https://github.com/yyfz/Pi3), [Fast FoundationStereo](https://github.com/NVlabs/Fast-FoundationStereo), and [WiLoR](https://github.com/rolpotamias/WiLoR). See [NOTICE.md](NOTICE.md) for source attribution and applicable terms.
