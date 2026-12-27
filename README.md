# StereoHand: Geometry-Aware Hand Motion Reconstruction from Egocentric Stereo Videos

[![Paper](https://img.shields.io/badge/arXiv-2611.36203-B31B1B?logo=arxiv)](https://arxiv.org/abs/2611.36203)
[![Project Website](https://img.shields.io/badge/StereoHand-Website-4CAF50?logo=googlechrome&logoColor=white)](https://stereohand.github.io/)
[![Model](https://img.shields.io/badge/Hugging_Face-Model-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/cskrren/StereoHand)
[![Demo](https://img.shields.io/badge/Video-Demo-547354)](https://stereohand.github.io/#demo)

Kerui Ren, Linning Xu, Tenghui Wang, Weipeng Zhong, Kaiwen Song, Mulin Yu<sup>†</sup>, Tao Lu<sup>†</sup>, Bo Dai

StereoHand reconstructs 3D hand motion and camera trajectories in metric world coordinates from synchronized stereo video. It fuses Pi3 and Fast FoundationStereo features to locate and reconstruct both hands. Dense Pi3 correspondences guide stereo SLAM, placing the hands in a shared world frame.

![StereoHand Figure 2. The full pipeline, stereo SLAM, and stereo hand reconstruction.](assets/pipeline.png)

## Environment setup

Use Linux with an NVIDIA GPU, a CUDA toolkit, and a compatible C++ compiler. We tested StereoHand with Python 3.11, PyTorch 2.6.0, torchvision 0.21.0, Triton 3.2.0, and OpenCV 4.11.0.

```bash
git clone https://github.com/stereohand/StereoHand.git
cd StereoHand
conda create -n stereohand python=3.11 -y
conda activate stereohand
# Install PyTorch 2.6.0 and torchvision 0.21.0 for your CUDA environment first.
python -m pip install numpy==1.26.4
python -m pip install --no-build-isolation chumpy==0.70
python -m pip install -e '.[cuda]'
export STEREOHAND_ASSETS=/path/to/assets
```

Check the paths in [reconstruct.json](configs/reconstruct.json) against your asset directory. You will need the Pi3 and Fast FoundationStereo source trees and weights, WiLoR with its config and weights, licensed MANO files under `WiLoR/mano_data/`, LingBot-Map source code, and DINOv2/SALAD retrieval assets.

## Data preprocessing

### Local stereo video

Extract synchronized left and right frames at **378 × 518** pixels per eye (height × width). Adjust each camera’s intrinsics for any resizing or cropping. Follow [sequence.example.json](configs/sequence.example.json) to save the image paths, timestamps, intrinsics, and left-to-right transform `T_right_from_left` with translation in meters.

### Prepared datasets

| Dataset | Manifest | Training | Inference |
| --- | --- | :---: | :---: |
| EgoPro | `egopro.json` | ✓ | ✓ |
| EgoStandard | `egostandard.json` | ✓ | ✓ |
| GenHumanEgo | `genhumanego.json` | — | ✓ |

For training, place `egopro.json` and `egostandard.json` in one manifest directory. Each scene needs paired frames, calibration, and hand annotations.

For inference, set the `sequence` field in [reconstruct.json](configs/reconstruct.json) before unpacking the checkpoint. Match the dataset name and scene to your manifest. For object storage, install `python -m pip install -e '.[cloud]'`.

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

GenHumanEgo uses camera2 as the left view (`prefix`) and camera3 as the right view (`right_prefix`). Set `frame_count` to the number of left frames. The loader keeps unique pairs within 2 ms and preserves the original frame IDs.

## Inference

Download [stereohand_v1.pt](https://huggingface.co/cskrren/StereoHand/resolve/main/stereohand_v1.pt) and unpack the Mask, MANO, and matching weights.

```bash
stereohand-unpack /path/to/stereohand_v1.pt \
  --config configs/reconstruct.json \
  --output outputs/unpacked_weights
```

For a local sequence, validate the first stereo pair and run reconstruction. For a prepared dataset, omit `--sequence` in both commands to use the scene configured above.

```bash
stereohand-reconstruct \
  --config outputs/unpacked_weights/reconstruct.json \
  --sequence /path/to/sequence.json --check-sequence

stereohand-reconstruct \
  --config outputs/unpacked_weights/reconstruct.json \
  --sequence /path/to/sequence.json \
  --output outputs/my_sequence --render
```

Choose a new output directory for each run. Install FFmpeg to export the overlay video with `--render`.

### Outputs

The first left camera defines the world frame. StereoHand uses the optimized camera trajectory to transform the hands into world coordinates.

| File | Contents |
|---|---|
| `hands_camera.npz`, `hands_world.npz` | MANO in the left-camera and world coordinate systems |
| `hands_camera_raw.npz`, `hands_world_raw.npz` | Hand predictions before offline refinement |
| `trajectory.npz`, `estimated.tum` | Metric camera-to-world poses and timestamps |
| `protocol.json`, `SUCCESS.json` | Effective configuration and completion statistics |
| `preview/index.html`, `preview/overlay.mp4` | Calibrated overlays with `--render` |

By default, StereoHand estimates one MANO shape per hand across the sequence and applies a 13-frame Savitzky–Golay filter to wrist positions and joint rotations. Set `hand_refinement` to `false` for raw predictions.

## Evaluation

The [150-scene split](evaluation/scenes.json) includes 50 EgoPro, 50 EgoStandard and 50 GenHumanEgo sequences. Use the unpacked v1 weights from **Inference** and the three [prepared manifests](evaluation/README.md). Run from the repository root.

```bash
git clone --filter=blob:none --no-checkout https://github.com/NTUYWANG103/EgoHandBench.git ../EgoHandBench
git -C ../EgoHandBench checkout 5a69d3aab2511771118eeadb55f4a8d295e5fd23 -- metrics utils

args=(--config outputs/unpacked_weights/reconstruct.json
      --manifests /path/to/manifests --output outputs/paper)
python -m evaluation predict "${args[@]}"
PYTHONPATH="../EgoHandBench:${PYTHONPATH}" python -m evaluation score "${args[@]}"
```

The default SLAM setting is `r3_d1_h4_n12` (radius 3, dilation 1, four historical and twelve new frames). Evaluation runs a second window schedule for hand reconstruction (3 + 13). The [evaluation guide](evaluation/README.md) details the split, alignment and metrics. Results are grouped by EgoSuite and GenHumanEgo in `outputs/paper/summary.json`.

## Training

Train the Mask and MANO branches on clips of 8–16 stereo pairs. Each branch uses 300k steps and a global batch size of 32. The released checkpoint includes the Pi3 matching weights trained for 200k steps with a global batch size of 64.

### Prepare the training configs

Check the initialization paths in the [Mask](configs/temporal/pi3_mask.json) and [MANO](configs/temporal/pi3_mano.json) templates. Temporal fine-tuning requires the frontend checkpoint, initial model, and trained delta for the selected branch.

```bash
python -m pip install -e '.[training,cloud]'

stereohand-prepare-training \
  --assets "$STEREOHAND_ASSETS" --data /path/to/manifests \
  --storage-config /path/to/rclone.conf \
  --global-batch-size 32 --batch-size-per-gpu 2 \
  --output outputs/train_temporal
```

### Launch training

This example uses 16 GPUs on one node with two clips per GPU. Set `stage` to `mask` or `mano`.

```bash
stage=mask
stereohand-train \
  --config "outputs/train_temporal/${stage}.yaml" \
  --stereo-config "outputs/train_temporal/${stage}.json" \
  --check-config

torchrun --standalone --nproc_per_node=16 -m stereohand.train \
  --config "outputs/train_temporal/${stage}.yaml" \
  --stereo-config "outputs/train_temporal/${stage}.json"
```

## Acknowledgements

StereoHand builds on components from [M³](https://github.com/InternRobotics/M3), [InfiniHand](https://github.com/infinihand/InfiniHand), [Pi3](https://github.com/yyfz/Pi3), [Fast FoundationStereo](https://github.com/NVlabs/Fast-FoundationStereo), and [WiLoR](https://github.com/rolpotamias/WiLoR). See [NOTICE.md](NOTICE.md) for source attribution and applicable terms.
