# StereoHand: Geometry-Aware Hand Motion Reconstruction from Egocentric Stereo Videos

[![Project Website](https://img.shields.io/badge/StereoHand-Website-4CAF50?logo=googlechrome&logoColor=white)](https://stereohand.github.io/)
[![Model](https://img.shields.io/badge/Hugging_Face-Model-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/cskrren/StereoHand)
[![Demo](https://img.shields.io/badge/Video-Demo-547354)](https://stereohand.github.io/#demo)

Kerui Ren, Linning Xu, Tenghui Wang, Weipeng Zhong, Kaiwen Song, Mulin Yu<sup>†</sup>, Tao Lu<sup>†</sup>, Bo Dai

## Pipeline

StereoHand reconstructs metric hand motion and camera trajectories from synchronized stereo video. The hand branches fuse Pi3 and Fast FoundationStereo features for hand localization and MANO reconstruction. Pi3 dense matching constrains stereo-temporal bundle adjustment, and the refined trajectory places the predicted hands in a shared world frame.

![StereoHand pipeline](assets/pipeline.png)

- **Training:** fit the Mask and MANO branches separately on calibrated clips of 8–16 stereo pairs. A separately trained Pi3 matching checkpoint supplies dense correspondences.
- **Inference:** predict hands and matches, track the stereo rig with local bundle adjustment, refine the keyframe graph globally, and export camera-space and world-space hands. A full window contains one reference, two retrieved historical, and thirteen new stereo pairs.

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
python -m pip install -e '.[cuda,test]'
```

See [Model assets](docs/ASSETS.md) for the required runtime sources and weights, including the separately licensed MANO models. For prepared object-storage datasets, also install `pip install -e '.[cloud]'`.

## Inference

### Checkpoints

Choose a joint inference checkpoint from [Hugging Face](https://huggingface.co/cskrren/StereoHand). Use the exact filename listed there. The [checkpoint guide](docs/INFERENCE.md#checkpoints) describes the available weights and historical profiles.

```bash
export STEREOHAND_ASSETS=/path/to/assets
stereohand-unpack /path/to/checkpoint.pt \
  --config configs/reconstruct.json \
  --output outputs/unpacked_weights
```

This writes a reconstruction config and three complete branch files. The joint bundle does not replace the external runtime source trees, licensed MANO assets, or retrieval assets.

### Inputs and calibration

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

Use a fresh output directory. The default offline hand refinement applies robust per-hand shape alignment and SG5 smoothing without changing camera poses. For raw predictions, precision options, and advanced runtime settings, see the [inference guide](docs/INFERENCE.md), [tracking options](docs/TRACKING_ACCELERATION.md), and [hand refinement](docs/GPU_POSTPROCESS.md).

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

python scripts/prepare_temporal_configs.py \
  --assets /path/to/assets --data /path/to/manifests \
  --storage-config /path/to/rclone.conf \
  --global-batch-size 32 --batch-size-per-gpu 2 \
  --output outputs/train_temporal

stage=mask  # or mano
torchrun --standalone --nproc_per_node=16 -m stereohand.train \
  --config "outputs/train_temporal/${stage}.yaml" \
  --stereo-config "outputs/train_temporal/${stage}.json"
```

The example uses one node with 16 GPUs. See the [training guide](docs/TRAINING.md) for data, initialization and config checks, and [temporal training](docs/TEMPORAL_TRAINING.md) for the loss definitions.

The training configs reference `vendor/infinihand/training` for the shared trainer and data components, and `frontend_checkpoint` for compatible hand-module initialization. StereoHand uses its own Pi3/FFS backbone, stereo fusion and SLAM. Full reconstruction loads the StereoHand branch checkpoints and does not require that InfiniHand initialization checkpoint.

## Evaluation

See [evaluation tools](docs/EVALUATION.md) for pose and hand outputs, [v0.2 validation](docs/RELEASE_V02.md) for the single-sequence checks, and the [project website](https://stereohand.github.io/) for qualitative comparisons.

## Acknowledgements

StereoHand builds on components from [M³](https://github.com/InternRobotics/M3), [InfiniHand](https://github.com/infinihand/InfiniHand), [Pi3](https://github.com/yyfz/Pi3), [Fast FoundationStereo](https://github.com/NVlabs/Fast-FoundationStereo), and [WiLoR](https://github.com/rolpotamias/WiLoR). See [NOTICE.md](NOTICE.md) for source attribution and applicable terms.
