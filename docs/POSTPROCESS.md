# Whole-sequence beta alignment and SG5

The selected pipeline has two steps, adapted from [InfiniHand d95dd6c](https://github.com/infinihand/InfiniHand/tree/d95dd6c3de1fcf53d94dc36ba48871fd51b8dc9b). It does not include joint-LSP depth refinement.

1. Estimate one beta vector for each hand slot across the entire sequence. Reject coefficient outliers with the upstream median/MAD rule (threshold 3.5), then average retained estimates. Short tracks use the median fallback. Re-decode MANO while preserving the wrist position.
2. Apply SG5: a five-frame quadratic fit for camera-space wrist translation and the global plus 15 local MANO rotations. Rotations are filtered in local SO(3) tangents. Actual timestamps are used. Missing detections and gaps over 1.5 nominal intervals split the filter; missing hands are not filled.

Beta remains fixed during smoothing. Each hand slot should refer to the same person over the sequence. Both steps are offline: shape estimation uses the whole clip and centered SG5 uses future frames. Validity flags and the SLAM trajectory are unchanged. The final camera-space MANO is transformed by the final globally optimized trajectory for world-space export.

`hand_refinement` defaults to `true` in reconstruction. Raw camera/world hand exports are preserved with `_raw` filenames. `POSTPROCESS.json` records the selected steps, shape statistics, gap policy and timing. Setting `hand_refinement: false` keeps the original hand output.

The standalone command supports `--ablation`, exporting raw, beta, sg5 and beta_sg5. It prefers the preserved raw input when called on an already refined reconstruction, so the filter is not applied twice. No masks, image intrinsics, ground-truth data or GPU are needed by the selected numerical refinement; it uses the predicted MANO parameters and the matching MANO assets/basis.

CUDA beta/SG5 and batched MANO decoding are available in v0.2. See
[GPU_POSTPROCESS.md](GPU_POSTPROCESS.md) for backend selection and measured parity.
