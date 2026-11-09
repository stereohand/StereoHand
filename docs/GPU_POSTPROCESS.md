# CUDA beta + SG5 refinement

StereoHand v0.2 adapts the relevant subset of [InfiniHand GPU postprocessing](https://github.com/infinihand/InfiniHand/blob/37e0a7d2c30f5fdda16af11bce67759c3b4b8f62/docs/GPU_POSTPROCESS.md), pinned at commit `37e0a7d2c30f5fdda16af11bce67759c3b4b8f62`.

## Included operations

1. Per-hand beta stabilization with the existing FP64 median/MAD rule, threshold 3.5, scale floor 0.001 and median fallback.
2. Batched SG5 fits for wrist positions and local SO(3) pose tangents. Fits use actual timestamps; missing detections and gaps over 1.5 median intervals split segments.
3. Chunked FP64 MANO re-decoding on CUDA, with the original WiLoR decoder and explicit left-hand basis A/B. The initial-beta decode check retains the existing 0.02 mm tolerance.
4. One upload/download boundary for camera-space predictions. The existing exporter then applies the final BA camera poses to the refined joints and vertices.

The combined path omits an intermediate fixed-beta mesh that SG5 does not consume; final decoding uses the fixed beta and smoothed pose. Invalid slots, output dtypes, wrist conventions and the camera trajectory are preserved.

The current inference pipeline has no Joint-LSP depth-grid objective, temporal depth DP or mask-based depth search. Their rasterization and packed-mask CUDA kernels are therefore not included. The temporal **training** mask-warp rasterizer remains a separate implementation.

## Configuration

```json
{
  "hand_refinement": true,
  "hand_refinement_backend": "auto",
  "hand_refinement_frame_batch": 128
}
```

`auto` chooses CUDA when available and otherwise uses the CPU reference. `cuda` requires a CUDA device; `cpu` selects the reference explicitly. Setting `hand_refinement: false` skips the refinement stage. `POSTPROCESS.json` records the effective backend, stage times, shape statistics and decode consistency check.

This is offline refinement: beta statistics use the whole clip, and centered SG5 uses future frames. Camera/world-space raw predictions are retained separately.

## Measured CPU/CUDA comparison

A800-SXM4-80GB, the same 150-frame EgoPro Align Chairs sequence, three warmed repeats with alternating CPU/CUDA order. The timing includes MANO model loading, host/device transfers, statistics, smoothing and decoding, and excludes archive I/O. CPU thread counts are four.

| Checkpoint set | CPU beta+SG5 | CUDA beta+SG5 | Speedup |
|---|---:|---:|---:|
| Non-temporal | 154.58 ms | 27.94 ms | 5.53× |
| Temporal MANO 85k / Mask 30k | 176.10 ms | 31.03 ms | 5.68× |

The largest absolute output difference is `5.96e-8` across the compared arrays. Beta-only output is identical; beta+SG5 and SG5-only camera geometry differ by at most `5.96e-8` meters (0.000060 mm). World-space geometry passes the same 2e-6 absolute tolerance. Invalid detections and output dtypes match exactly. Single-frame and no-detection clips also pass.

These are refinement-stage timings. Saving NPZ archives and the main neural/SLAM computation are measured separately.

## Reproduce

```bash
python scripts/benchmark_postprocess.py \
  --config configs/reconstruct.json \
  --prediction outputs/my_sequence \
  --output reports/postprocess.json
```

The comparison runs beta-only, SG5-only, beta+SG5 and a no-op control, then checks output parity and world-space transforms. Its prediction directory must contain preserved raw camera hands and the final trajectory. Create the output report's parent directory first.

Numerical tests cover rotations near zero and pi, irregular timestamps, missing hands, large gaps and robust beta outliers:

```bash
python -m unittest discover -s tests -p test_gpu_postprocess.py -v
```
