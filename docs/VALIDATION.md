# Validation

For the current integrated release, see [v0.2 validation](RELEASE_V02.md).
The following sections retain the earlier SLAM v1 protocol and measurements.

Checked on the 150-frame EgoPro Align Chairs scene (`01d27f3f-756a-4751-a52c-15904aa129c1`), using Pi3 Mask 300k / MANO 180k, left-hand basis B, 3 historical plus 13 new stereo timestamps, calibrated stereo, and loop closure.

| Mode | Sim(3) ATE RMSE, cm | SE(3) ATE RMSE, cm | Keyframes | Verified loop pairs |
|---|---:|---:|---:|---:|
| Frozen SLAM v1 regression | 1.7229 | 1.8089 | 75 | 25 |
| Online motion masks, default general-sequence mode | 1.7219 | 1.8018 | 75 | 30 |

The regression uses the frozen v1 motion-score cache. Its 12 inference windows, keyframes and all matching-factor fingerprints match v1. Final camera centers differ by less than 1e-8 mm from the archived TUM export. The default online mode builds motion masks from current feature projections instead of reading a scene-specific cache; it is a separately evaluated mode and changes BA factors. This scene shows comparable average trajectory error. The maximum unaligned center displacement between modes is 19.09 mm, so they are not numerically identical.

Both complete runs exported 150 camera poses and hand predictions. All world-space joints were checked against the camera-space predictions transformed by the final global trajectory. There were 251 predicted-valid hand slots; hand validity includes mask presence. Raw model validity is distinct from the evaluation's GT-valid scoring set.

The measured reconstruction times were 1203.3 s and 1202.2 s, including model loading and result export, excluding preview rendering. They are one run per mode and are not a speed benchmark. Peak allocated GPU memory was approximately 18.1 GB.

[Machine-readable SLAM results](slam_validation.json).

CPU validation covers retrieval exclusions, two-eye PnP geometry, outlier rejection, transactional loop rollback, final-pose hand export, empty-mask suppression, calibration and image ordering, robust beta, temporal gap handling and SO(3) smoothing. Package wheel construction and command-line import were also checked. Numeric shape/temporal/depth-path helpers match the pinned InfiniHand source.

## Historical hand refinement ablation

All conditions use the same raw Mask 300k / MANO 180k predictions, left basis B, final frozen-v1 camera trajectory and 247 GT-valid hand instances. The model predicted all 247 annotated instances, plus 4 additional hand slots. GT is only used for evaluation; masks, joints and crop-camera tensors used by refinement come from the network. World evaluation shares one camera-center SE(3) alignment and no per-hand or scale fitting.

| Condition | Camera MPJPE (mm) | World MPJPE (mm) | Wrist absolute z error (mm) | World acceleration error (m/s²) |
|---|---:|---:|---:|---:|
| Raw | 14.945 | 33.155 | 10.787 | 2.309 |
| Fixed beta | 15.025 | 33.166 | 10.787 | 2.314 |
| Joint LSP | 16.045 | 33.638 | 12.780 | 1.887 |
| SG5 | 15.043 | 33.360 | 10.864 | 1.946 |
| Beta + LSP | 15.437 | 33.155 | 12.361 | 1.875 |
| Beta + LSP + SG5 | 15.668 | 33.351 | 12.388 | 1.831 |

Fixed beta removes shape variation with a small positional change (+0.08 mm camera MPJPE). SG5 reduces acceleration error by 15.7%, with +0.10 mm camera MPJPE. Joint LSP improves right-hand MPJPE (15.40 → 13.79 mm), but worsens the left hand (14.53 → 18.08 mm); mean left-wrist signed z error shifts from −2.47 to −13.65 mm. No depth candidate hits the search boundary, and no LSP stage falls back.

The complete combination reduces acceleration error by 20.7% but increases camera MPJPE by 4.8%. The selected production pipeline is now whole-sequence beta alignment plus SG5, evaluated below. Joint-LSP has been removed from that pipeline; the table above records the earlier controlled comparison.

The full combined numerical refinement took 6.61 s for this clip when reusing the already computed beta+LSP stage, excluding data loading, NPZ writing and visualization. This is a single timing, not a benchmark.

This 247-instance protocol differs from the earlier old/new-checkpoint comparison's 243-instance intersection. Its MPJPE should not be directly compared to that earlier aggregate.

[Machine-readable hand results and refinement receipts](hand_refinement_validation.json).

Local effects matter: joint LSP reduces frame 118 camera MPJPE from 320.3 to 128.5 mm, but increases frame 129 from 20.1 to 80.2 mm. Frame 118 has hands at the image boundary and remains inaccurate after refinement. Similar image projections can therefore conceal different 3D depth errors; inspect both the stereo overlays and world-space curves.

## Selected default: sequence beta + SG5

On the same 150 frames and 247 GT-valid hand instances, camera MPJPE changes from 14.945 to 15.117 mm; world MPJPE from 33.155 to 33.374 mm; wrist absolute z error from 10.787 to 10.864 mm. World acceleration error falls from 2.309 to 1.951 m/s^2 (15.5% reduction). Beta is fixed per hand across the whole sequence; the camera trajectory is identical. Joint-LSP is excluded.

[Selected-mode metrics](selected_refinement_validation.json).
