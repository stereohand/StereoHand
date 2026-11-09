# Loop retrieval and verification

## Additional runtime acceleration (8/4 FFS)

Three independent options under `model.tracking_acceleration` extend the
earlier retrieval/PnP changes documented below:

- `loop_geometry_only`: when hand-mask filtering is disabled, omit decoder tap
  extraction, stereo hand-feature fusion and Mask inference from loop queries.
  Tracking still predicts both Mask and MANO. Geometric/descriptor outputs,
  candidate batching, thresholds and factor order are retained.
- `loop_gpu_conversion`: keep factors on GPU through canonical-point gathering,
  validity/depth/motion gating and compaction. Transfer retained observations
  to CPU PnP. Preserve the original CPU log operation, RANSAC seed, precision
  and sample ordering.
- `pi3_encoder_cache_mib`: bound independent image-token storage; the default
  budget is 1024 MiB. Keys reuse the stereo cache's content digests and identify
  each eye. Weight/buffer changes, normalization changes and execution-setting
  changes invalidate entries. Joint decoder outputs are never cached. An
  all-hit window skips encoding; any miss runs the original complete batch
  rather than a smaller batch with potentially different rounding.

Reconfiguring acceleration clears both feature caches. Disabling these options
restores the reference path. The encoder cache requires the stereo content-key
cache; it bypasses caching when no keys are available. All returned cached
features have independent storage.

These inference-source changes require rebuilding an existing startup snapshot
once with `scripts/export_inference_cache.py`; the weight fingerprints remain
unchanged. The historical startup-cache reuse statement below applies only to
the earlier retrieval/PnP-only change.

The independent `mask`, `gpu`, `encoder` and combined `all` variants are measured
with `scripts/benchmark_loop_acceleration.py`. Tracking shapes and the initial
2/3/4-stereo-timestamp loop shapes are warmed before timing. Use
`scripts/compare_matching_runs.py` to check final trajectory/MANO arrays,
selected factors, keyframes, scales and loop receipts against an 8/4 reference.

### Additional runtime validation

On the same 150-timestamp EgoPro scene below, each single option and the combined
configuration preserve all 59 trajectory/raw/refined MANO arrays, local-factor
hashes, keyframe decisions and loop receipts exactly. ATE remains 1.794180 cm;
the 74 queries still check 183 candidates and accept 30 pairs. All 62 tests pass
on A800 with no skips. The rebuilt startup snapshot retains all 3391 parameter
and buffer fingerprints. Real-image Tracking and loop-window comparisons also
confirm exact geometry/descriptor outputs when reusing image tokens across
different batch sizes.

A final serial A800 pair warms Tracking and all three loop-window shapes before
measurement. Times sum the same disjoint compute stages and exclude input reads,
output writes, initialization/capture, final MANO refinement/export and unmeasured
bookkeeping. Loop inference is included in loop proposal and must not be added
again. These are single full-scene measurements, not multi-scene speed estimates.

| Stage | 8/4 baseline (s) | Three options enabled (s) | Time reduction |
| --- | ---: | ---: | ---: |
| Loop network inference | 16.920 | 11.568 | 31.6% |
| Complete loop proposal | 48.669 | 38.250 | 21.4% |
| Core compute stage sum | 161.888 | 148.758 | 8.1% |

The encoder cache skips all 62 loop encoder batches, while the joint decoder
still runs on every query batch. It stores 300 images in 585.35 MiB, with zero
evictions under the 1024 MiB budget. Tracking's 12 partially new batches retain
their original full-batch encoder execution.

The default reconstruction config enables all three options. Detailed receipts,
the fully warmed pair and separately labelled initial single-option measurements
are in [loop_runtime_acceleration_results.json](loop_runtime_acceleration_results.json).

## Earlier retrieval/PnP acceleration

The reconstruction pipeline uses the accelerated `LeftDatabase` and
`verify_pair` directly. No extra configuration flag is required. This change
integrates the supplied `loop_acceleration.patch` on top of the packed startup
cache release, `5d63e207a7d2539f9695bb0f4e4b0608b01632b7`.

## Implementation

SALAD descriptors are stored in an append-only, growable float32 matrix.
Queries reuse a bounded subtraction buffer instead of stacking all historical
vectors. They compute the original L2 distance in blocks, select the top-k
boundary, and order candidates by distance and insertion order. Temporal
exclusion and already-connected keyframe filtering retain their original
behavior, including equal-distance ties.

PnP verification packs rounded int32 pixel pairs into collision-free int64
keys for one-dimensional deduplication. Coordinates outside the int32 range
use the original int64 two-column implementation. It also reuses float64
intrinsics and rejects insufficient retained observations before calculating
pixel coverage.

The geometric checks retain four stereo/temporal directions, at most 4,096
RANSAC samples per direction, 1,000 RANSAC iterations, iterative pose
refinement, and the existing thresholds. Candidate batching, model weights,
canonical pointmaps, graph updates and BA rollback are unchanged. The
existing model startup cache can be reused because inference model sources
and assets are unchanged.

These are CPU data-layout and selection optimizations. They add no custom
CUDA kernel and do not change the SALAD, Pi3, FFS or matching networks.

## Reproduce

The frozen pre-change implementation is retained only in
`tests/reference/loop_reference.py`. Tests compare candidate IDs, their order
and distances, acceptance/rejection receipts, and every retained factor.

```bash
python -m unittest discover -s tests -p 'test_loop*.py' -v
python scripts/benchmark_loop.py --repeats 9 --output outputs/loop_benchmark.json
python scripts/profile_pipeline.py --config /path/to/reconstruct.json \
  --output outputs/loop_profile --frames 150
```

The CPU microbenchmark alternates reference and accelerated calls, uses two
warm-ups and nine measured repeats, and reports medians with one CPU thread.
Retrieval timings use populated databases and exclude initial history
construction. It measures retrieval and verification functions separately
from neural inference. The full-pipeline profiler additionally records
`loop/descriptor_retrieval`; it is nested inside `loop/SALAD_retrieval` and
`loop/proposal`, so these inclusive timings must not be added together.

## Integrated validation

The reference and integrated versions ran serially on the same single A800
job, with the same packed model cache, Mask step 300000, MANO step 180000,
Pi32 matching, CUDA local/global BA, and beta+SG5 hand postprocessing.
The EgoPro scene `01d27f3f-756a-4751-a52c-15904aa129c1` contains 150 input
timestamps at 378 by 518 pixels, with 3 history and 13 new timestamps per
tracking window. Both runs use all 150 timestamps and select 75 keyframes.
All 39 repository tests passed on the cluster, including the 19 loop tests.

| Full-sequence stage | Reference seconds | Integrated seconds |
| --- | ---: | ---: |
| Descriptor database retrieval, 74 queries | 0.04511 | 0.04520 |
| SALAD plus database retrieval, 74 queries | 0.74455 | 0.75898 |
| Geometric verification, 183 candidate pairs | 8.70569 | 1.77598 |
| Complete loop proposals, 74 queries | 77.46152 | 71.86272 |
| Complete instrumented reconstruction | 284.23606 | 282.48543 |

Geometric verification is 4.90 times faster and total loop-proposal time is
7.2% lower in this paired run. Retrieval is effectively unchanged for this
short history. Tracking/matching computation, model inference and output
latency limit the end-to-end gain. The complete timings are single runs and
include filesystem/host variability. Internal `results.json` reconstruction
times are 284.19 and 278.72 seconds; the larger instrumented values above
also include final receipt writes and wrapper overhead.

All 74 loop receipts match exactly after excluding elapsed time: candidate
IDs, order and distances, all 183 verification checks, 30 accepted pairs,
120 applied loop edges and rollback decisions. Keyframes, all poses, depth
scales, protocol/graph counts and all 59 arrays in the trajectory and
raw/refined camera/world MANO exports also match (corresponding NaNs compare
equal). The full graph retains 2,078 edges and 74 global BA calls.

| Pose metric | Reference | Integrated |
| --- | ---: | ---: |
| ATE RMSE, SE(3) alignment, cm | 1.79418035 | 1.79418035 |
| Adjacent-frame translation RPE RMSE, cm | 0.74007494 | 0.74007494 |
| Adjacent-frame rotation RPE RMSE, degrees | 0.37757556 | 0.37757556 |

Server CPU microbenchmarks with 9 paired repeats also retain exactly equal
outputs. Retrieval speedups at 75/1000/5000 history entries are
1.20/2.46/3.58 times. Verification speedups are 5.58 times for 25k clean
points per direction and 8.46/6.56/2.44 times for 100k points with
0%/20%/75% outliers. These synthetic measurements are separate from the
full-sequence results above.

Detailed measurements and correctness receipts are in
[loop_acceleration_results.json](loop_acceleration_results.json).
