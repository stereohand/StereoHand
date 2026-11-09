# Tracking network inference

The example reconstruction config enables these runtime options:

```json
"tracking_acceleration": {
  "stereo_cache_mib": 512,
  "skip_reverse_geometry": true,
  "reuse_tap_alignment": true,
  "cuda_rope": true,
  "ffs_cuda_graph": true
}
```

Place these under `model`. Set the cache capacity to zero and all four
booleans to false to restore the original work. Missing options
default to disabled for existing configurations. The `SUCCESS.json` receipt
records the active options and cache hits, misses, evictions and allocated
tensor bytes under `tracking_acceleration`.

## What is reused

Each synchronized stereo pair has frame-independent FFS measurements:
patch correspondence, confidence, aligned geometry, full-resolution right
correspondence and stereo confidence. A model-local LRU cache keeps these
tensors on the GPU and reuses them in overlapping tracking and loop windows.
It retains at most the configured payload bytes; temporary inference tensors
and output concatenation use additional memory. Individual rows own their
storage and returned batches cannot mutate stored results.

Keys include the actual left/right image contents, calibration, rig transform,
support mask, shapes and dtypes. Model parameter/buffer versions, device,
precision flags and stereo iterations invalidate the cache on changes.
Content hashing still transfers the input batch to CPU and synchronizes it;
the synchronized benchmarks include that cost. It avoids stale frame-ID hits
across scenes or calibration changes.

Reverse stereo disparity is still computed for left/right consistency.
Only its unused geometry hook and full-resolution geometry interpolation are
skipped. The right Pi3 feature alignment is evaluated once and supplied to
the two independently trained Mask/MANO fusion branches.

Pi3 encoder and joint decoder run on every current window. Descriptors,
pointmaps, poses, masks and MANO predictions are not reused across windows.
Weights, the hand register token, image resolution, FFS iterations, matching
thresholds and BA policies retain their reference settings.

## RoPE and FFS CUDA execution

The CUDA RoPE2D kernel fuses position lookup and rotation while preserving
the reference FP32/FP16/BF16 rounding order. The position table capacity comes
from the known image patch grid, avoiding a CPU `positions.max()` synchronization.
All three shared RoPE instances use the adapter; the original forward remains
available when acceleration is disabled or gradients are enabled.

FFS uses one CUDA Graph for both stereo directions, with the original
iteration count and FP16 autocast. Instance-local adapters cache the exact
normalization constants and EdgeNeXt shape positional encoding, eliminating
their repeated CPU allocations/copies. Geometry upsampling remains outside
the graph and runs only when consumed. Graph replay copies inputs into static
buffers and clones outputs to prevent later replays from overwriting results.
No external Pi3 or FFS installation is edited.

The graph retains one shape bucket; other shapes execute eagerly. Initial
warmup/capture costs and graph replay/fallback counts are reported in
`tracking_acceleration.cuda`. Complete-scene timings include first capture;
microbenchmark steady-state timings report capture separately. Graphs consume
additional GPU memory. Reconfigure tracking acceleration after changing
weights, device, precision or stereo iterations; this releases the graph
buckets and restores original instance attributes before applying new options.
This integration enables RoPE and FFS only; MANO Graph and CUDA factor filtering
are not included.

## Startup cache integration

Export a new local snapshot after this source upgrade:

```bash
python scripts/export_inference_cache.py --config configs/reconstruct.json \
  --output outputs/tracking_model_cache
```

Run with `outputs/tracking_model_cache/reconstruct.json`. Runtime tracking
options are applied after restoring the six model components, so subsequent
option/capacity changes do not require another weight export. Source and
weight checks remain active. The stereo result cache starts empty per model.
The exporter constructs unwrapped modules so runtime closures/graphs are never
serialized in the model snapshot.

## Reproduce validation

```bash
python -m unittest discover -s tests -v
python scripts/benchmark_tracking.py \
  --config outputs/tracking_model_cache/reconstruct.json \
  --output outputs/tracking_micro --repeats 3
```

The benchmark uses the frozen pre-tracking inference method in
`tests/reference_tracking/shared_heads.py`. It compares all returned tensors
for overlapping N=16, N=8 and loop N=4 batches, then alternates three modes:
reference, cleanup only, and cleanup plus cache. Each trial starts with an
empty stereo cache. Timing includes synchronization and cache-key generation.

For full-scene validation, run `scripts/profile_pipeline.py` on the
pre-tracking release and this version with the same scene, checkpoints and
settings, each using its compatible startup snapshot. Enable
`--audit-factor-hashes` in both runs, then use
`scripts/compare_matching_runs.py REFERENCE_OUTPUT CANDIDATE_OUTPUT` and
`scripts/benchmark_accel.py --reference REFERENCE_OUTPUT --output CANDIDATE_OUTPUT --gt GT_NPZ`.
Ground truth is used only in scoring.

To compare RoPE + FFS against the stereo-cache baseline with alternating
warmed timing rounds:

```bash
python scripts/benchmark_cuda_inference.py \
  --config outputs/tracking_model_cache/reconstruct.json \
  --reference outputs/tracking_micro --output outputs/rope_ffs_micro \
  --modes baseline,rope_ffs --paired
```

The reference directory must contain the original tensor outputs written by
`benchmark_tracking.py` for the same inputs and weights. Unit tests exercise
the actual upstream RoPE when Pi3 is importable or `STEREOHAND_PI3_REPO` points
to its source checkout.

## Integrated measurements (2026-11-05)

Single A800-SXM4-80GB, PyTorch 2.6.0+cu124, EgoPro
`01d27f3f-756a-4751-a52c-15904aa129c1`, 150 timestamps at 378×518,
3 history + 13 new frames, Mask 300000, MANO 180000 and Pi32 matching.
Both comparisons retain startup caching, lazy matching, accelerated loop
verification, CUDA BA and hand refinement. Each full comparison is a serial
pair on one GPU. Full wall time includes model startup, first-use overhead,
graph capture where enabled, and final file exports; BA extension compilation
and sequence construction are outside that timer.

The first pair measures stereo caching and the two cleanup options against
the pre-tracking release `53b214a3f2ede41acbb17db6ad2ccb2ed181a26c`:

| Stage | Before (s) | Stereo cache + cleanup (s) |
|---|---:|---:|
| Model initialization/loading/audit | 7.208 | 6.538 |
| Tracking network inference | 43.101 | 40.685 |
| Tracking matching + keyframe selection | 65.475 | 64.450 |
| Loop proposal including network/verification | 72.156 | 50.177 |
| Loop network alone (nested in proposal) | 41.146 | 18.948 |
| Complete reconstruction wall | 248.738 | 225.274 |

The cache records 278 hits and 150 misses, retaining 372.1 MiB without
evictions. All 238 returned microbenchmark tensors are exact. The 50-test
suite and full comparison pass, including 59 trajectory/MANO arrays,
local-factor byte hashes, keyframe decisions, all inference windows and loop
receipts excluding time fields. SE(3) ATE RMSE remains 1.794180 cm, with RPE
0.740075 cm / 0.377576°.

RoPE + FFS is measured separately against that stereo-cache baseline.
Three alternating warmed microbenchmark rounds give median Tracking time
10.994 → 9.152 s (16.8% lower), loop inference 0.304 → 0.273 s,
and combined 11.299 → 9.425 s. Both modes match all 238 original tensors;
the candidate uses all three RoPE instances and the FFS graph with zero
fallbacks. Graph warmup/capture is excluded only from these warmed micro
timings, and recorded in the receipt.

The second complete-scene pair measures the additional RoPE + FFS change:

| Stage | Stereo cache baseline (s) | With RoPE + FFS (s) |
|---|---:|---:|
| Model initialization/loading/audit | 6.719 | 6.236 |
| Tracking network inference | 40.872 | 34.939 |
| Tracking matching + keyframe selection | 65.339 | 64.372 |
| Loop proposal including network/verification | 50.260 | 48.129 |
| Loop network alone (nested in proposal) | 18.965 | 17.403 |
| Last frame processed, before final exports | 200.116 | 196.266 |
| Complete reconstruction wall | 213.300 | 235.632 |

Tracking network time falls 14.5%, including first graph capture. The candidate
records 7548 CUDA RoPE calls, 300 FFS graph replays, one shape bucket, zero
fallbacks and 2.598 s of graph warmup/capture. Peak allocated GPU memory is
18.77 → 18.80 GiB. The 53-test suite has no skips. Full outputs, local-factor
byte hashes and all online decisions remain exact; ATE and RPE retain the
values above. Both rebuilt startup snapshots preserve all 3391 tensor
fingerprints, including nonpersistent buffers.

This pair does not establish an end-to-end speedup: the interval after the
last frame grows from 13.184 to 39.366 s during final postprocessing and file
output. Direct NPZ writes take 0.758 → 5.015 s and refinement plus its exports
take 5.988 → 9.546 s. Shared-storage output variability affects full wall
timing; the observed network gain and complete-wall measurements are reported
separately. Do not sum nested loop/network timings or combine percentages from
the two independently measured pairs.

The complete receipts, stage measurements and exact-output comparisons are
in [`tracking_acceleration_results.json`](tracking_acceleration_results.json).

## FFS forward/reverse schedule

The default reconstruction configuration now uses 8 forward iterations and
4 reverse iterations, set by `model.tracking_acceleration.stereo_forward_iters`
and `stereo_reverse_iters`. These runtime settings use the FFS CUDA Graph path;
the two iteration counts have separate bounded graph buckets. Reconfiguring
acceleration clears the stereo feature cache. Configurations without these
keys retain the original symmetric `stereo.iters` schedule.

The earlier acceleration measurements above used 8/8. In the subsequent
150-timestamp EgoPro ablation, 8/4 preserves the 8/8 trajectory, BA observations,
keyframes and loop receipts exactly. Camera SE(3) ATE remains 1.794180 cm.
Mask/MANO outputs change slightly: on the same 242 GT-valid hands across all
six schedules, refined camera-space MPJPE is 12.1215 mm versus 12.2288 mm for
8/8; both detect all 247 GT-valid hands. This is one-scene evidence.

The matched single-GPU run measures Tracking inference at 30.2876 s versus
31.1498 s for 8/8. The sum of network, matching/selection, loop proposal, local
BA and global BA/graph assembly is 161.6304 s versus 164.8687 s. Loading,
saving, initialization, graph capture, final MANO refinement and unmeasured
bookkeeping are excluded. These sums are not end-to-end wall time.
