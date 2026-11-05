# Loop retrieval and verification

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
