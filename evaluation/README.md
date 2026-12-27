# StereoHand evaluation

Follow [Environment setup, Inference and Evaluation](../README.md#evaluation) from the repository root. The commands evaluate the released StereoHand model on full sequences. They do not train the model or run competing methods.

## Inputs

Use the three prepared manifests named `egopro.json`, `egostandard.json` and `genhumanego.json`. Each has a `dataset_name` and a `scenes` list. A scene contains `name`, `prefix` and `right_prefix`. The [split](scenes.json) prefixes the manifest name with the dataset, e.g. `egopro_00e02dbe-7908-439e-9bb4-892e6720eb5c` maps to `00e02dbe-7908-439e-9bb4-892e6720eb5c`. For remote paths install `.[cloud]` and add `--storage /path/to/rclone.conf` to both commands.

| Source | Scenes | Stereo pairs | Right view |
|---|---:|---:|---|
| EgoPro | 50 | 48,415 | synchronized stereo_metadata.json |
| EgoStandard | 50 | 55,932 | synchronized stereo_metadata.json |
| GenHumanEgo | 50 | 49,549 | camera3 paired with camera2 within 2 ms |

The input is the prepared 518 × 378 virtual stereo pair with calibrated intrinsics, metric extrinsics and source frame IDs. For GenHumanEgo include `frame_count` in the manifest and the matching `SUCCESS.json` metadata receipt for each view. See [pairing](../stereohand/genhumanego.py) and [stereo loading](../stereohand/dataloader.py). The split lists identifiers and paired frame counts. Images, annotations, licensed MANO assets and dataset conversion from raw recordings are external.

Scoring reads the left `metadata.json` in left/right hand order. Each frame supplies `intrinsics`, `camera_to_world`, `camera_valid`, per-hand `hand_valid` flags and paths to `camera_mano` (NPZ key `params_61`) and `camera_joints` (key `joints`). MANO parameters contain 48 axis-angle values, 10 shape coefficients and the 3D wrist in metres. The decoder checks the 16 regressed joints against stored annotations within 0.1 mm. Prediction uses RGB and calibration with predicted masks.

**Split provenance.** Of 246 candidate sequences, the original selection retained 50 per dataset ranked by the lowest SE(3) ATE across six SLAM settings. The Mask 75k training mixture included the cohort containing these scenes. Interpret the results as development-set measurements. The same fixed SLAM setting is used for all 150 sequences during evaluation.

## Running and scoring

Use MANO 110k, Mask 75k and Pi3 matching (pi32) from `stereohand_v1.pt`. For a single sequence append `--scene egopro_00e02dbe-7908-439e-9bb4-892e6720eb5c` to both commands. A single-scene summary stays in its scene folder. Rerun `predict` to resume completed passes. Use a fresh output directory when changing assets or data.

| Pass | History + new | Saved predictions |
|---|---|---|
| Hands | 3 + 13 | `hands.npz` with fixed shape and a 13-frame Savitzky–Golay filter |
| SLAM | 4 + 12 | `trajectory.npz` with metric left camera-to-world poses |

Both passes use matching radius 3, dilation 1, CUDA rig BA, core/auxiliary keyframes, threshold 0.333 and windowed global BA without loop closure. SLAM skips MANO decoding. `protocol.json` records the effective configuration. Scoring requires matching IDs and timestamps across the two passes and annotations.

- **Camera-space hands (Table 1).** [EgoHandBench](https://github.com/NTUYWANG103/EgoHandBench) pools detection, joint and temporal samples. F1 and FAcc are fractions. Absolute, wrist-relative and Procrustes-aligned MPJPE are in mm, EPE2D in pixels and jitter in mm/frame².
- **World-space hands (Table 2).** Transform the camera-space hands using the SLAM trajectory after a single rigid alignment without scale fitting. Split each hand at invalid frames and gaps above 1.5 times the median interval. Keep runs of at least 16 frames. Following [HaWoR](https://github.com/ThunderVVV/HaWoR), W and WA measure MPJPE in mm after similarity alignment on the first two or all frames of each 100-frame chunk. RTE is rigidly aligned wrist error as a percentage of ground-truth wrist path length. Accel measures the timestamp-aware acceleration error in m/s². Pool samples across scenes.
- **Tracking (Table 3).** Average per-sequence SE(3) ATE RMSE in cm and consecutive-frame rotation RPE RMSE in degrees. Exclude invalid camera poses and pairs across timestamp gaps.

The full summary pools EgoPro and EgoStandard as EgoSuite and reports GenHumanEgo separately. Empty world-space metrics are recorded as null alongside their sample counts.
