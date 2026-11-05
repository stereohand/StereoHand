# EgoPro refinement comparison

The separate evaluation helper reproduces the before/after report for the validated EgoPro Align Chairs scene. It is not used by reconstruction or refinement. Install plotting dependencies with `pip install -e '.[evaluation]'`.

```bash
python evaluation/compare_egopro_refinement.py \
  --root /path/to/refinement_ablation \
  --inputs /path/to/evaluation/inputs.npz \
  --trajectory /path/to/reconstruction/trajectory.npz
```

`--root` contains the condition directories written by `stereohand.refinement.cli --ablation`. The evaluation-only input NPZ contains:

- `images`, `right_images`: RGB uint8 `[T,378,518,3]`.
- `K`, `KR`: image intrinsics `[T,3,3]`.
- `T_rl`: right-from-left calibration `[T,4,4]`, translations in meters.
- `gt`: annotated camera-space joints `[T,2,21,3]`, meters, right/left slots.
- `gt_valid`: valid annotation slots `[T,2]`.
- `gt_c2w`: annotation camera-to-world `[T,4,4]`.
- `gt_world`: the same annotated joints in the ground-truth world frame.
- `source_frame_ids`, `timestamps`: source IDs and seconds, identical to the prediction export.

All conditions share the intersection of annotated-valid and prediction-valid hands. Camera/relative/world MPJPE, wrist depth error, both-eye reprojection error, acceleration error, and shape variation are reported. World alignment is fitted once from camera centers, with SE(3) only, and shared by all conditions. Acceleration uses actual timestamps and excludes gaps and missing detections.

The generated page includes a quantitative table, frame/case selectors, camera-space mesh overlays, world-space joint visualization, error/depth curves and a two-column raw-versus-beta+SG5 projection video. `--reuse-images` refreshes metrics and curves while retaining existing rendered frame images. FFmpeg is used for browser-compatible H.264 when installed.
