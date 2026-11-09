# MASt3R CUDA factor matching

v0.2 defaults to radius/dilation **3/1**, a 7×7 integer descriptor search
window. The 2026-11-05 radius-12 measurements below are historical controls.
The integrated 3/1 schedule reproduces the restored 150-frame experiment;
see [v0.2 validation](RELEASE_V02.md).

## Configuration

Set the top-level field in the reconstruction configuration:

```json
{"matching_backend": "mast3r_fp16", "matching_radius": 3, "matching_dilation": 1}
```

| Backend | Coordinate search | Acceptance score | Use |
| --- | --- | --- | --- |
| `mast3r_fp16` | CUDA, FP16, block 128 | Original FP32 descriptors | Default |
| `mast3r_fp32` | CUDA, FP32, block 16 | Original FP32 descriptors | Precision control |
| `triton` | Previous Triton implementation | Previous implementation | Baseline / switch back |
| `torch` | Previous PyTorch implementation | Previous implementation | Reference/debugging |

The effective backend is recorded in `protocol.json`, `results.json` and
`SUCCESS.json`, including when omitted from an older config. CUDA compilation
runs before reconstruction timing. The existing CUDA toolkit and `.[cuda]`
dependencies are sufficient. CUDA build failures are reported directly.

## Data flow

1. Existing geometry projects each source point into the target image. Preserve
   this initialization, calibration, depth, pose and valid-depth filtering.
2. Bilinearly sample the raw source descriptor at the source pixel and normalize
   it in FP32. The factor builder already caches normalized FP32 target features.
3. Round the projected center with `torch.round`. Inspect the integer
   **7 × 7** default window: offsets from -3 to +3 on both axes, at dilation 1.
   At image boundaries, ignore candidates outside the image.
4. One CUDA thread handles one query. Cast descriptors to FP16 and accumulate
   each dot product sequentially in the official kernel's scalar type. Select
   the maximum; ties follow row-major order. The selected radius/dilation applies
   to tracking and retrieval factor builders within the reconstruction context.
5. Read the selected target descriptor from the original FP32 map and recompute
   its cosine score with the FP32 source query. The backward search uses the same
   backend. Keep forward/backward cosine >= 0.65 and cycle error <= 2 pixels.
6. Existing motion, stereo, support and geometry gates build the factors passed
   to local BA and the global graph. Loop retrieval, PnP and BA remain unchanged.

Coordinate order is `(x,y)`. Source and target are `[H,W,C]`; query and projected
coordinates are float32 `[N,2]` on the same CUDA device. The target must already
be normalized float32. Empty queries return empty outputs. An entirely invalid
window returns its top-left candidate and score `-inf`, so existing gates reject
it. Matching does not consume ground truth.

FP16 may select a different pixel from FP32. Recomputing acceptance scores in
FP32 preserves the meaning of the threshold, not bitwise equivalence to Triton.

## Code map and scope

| File | Responsibility |
| --- | --- |
| `stereohand/slam/factor_search.py` | Backend selection, source sampling, CUDA loading, FP32 score reconstruction |
| `stereohand/slam/csrc/mast3r_refine.cu` | Dense CUDA refinement with selectable radius/dilation |
| `stereohand/slam/factor_cache.py` | Lazy tracking factors, both search directions |
| `stereohand/slam/factors.py` | Eager tracking and loop factors, both directions |
| `stereohand/slam/loop.py` | Propagate backend to loop factor construction |
| `stereohand/reconstruction.py` | Read config, warm compilation, propagate backend and record it |
| `tests/test_factor_search.py` | Dispatch, boundaries, negative scores, ties, sparse counts and stream checks |
| `scripts/validate_mast3r_search.py` | Real captured-query comparison with the measured adapter |

The dispatcher is scoped to factor builders. It returns `None` for the unused
third gap value. Generic `fast_matching.search`, `adaptive_match`, and
`joint_match` retain their original radius/gap semantics. There is no global
monkeypatch, and separate reconstruction calls can select different backends.

## Official source and changes

Source: [MASt3R-SLAM matching_kernels.cu](https://github.com/rmurai0610/MASt3R-SLAM/blob/e6f4e3d474fad0e11f561482012be864ba8c3f17/mast3r_slam/backend/src/matching_kernels.cu),
commit `e6f4e3d474fad0e11f561482012be864ba8c3f17`.
The upstream [CC BY-NC-SA 4.0 notice](../stereohand/slam/csrc/mast3r_LICENSE.md)
is retained beside the CUDA source.

Retained: one thread per query, sequential scalar-type dot product, and feature
refinement. Adaptations: selectable radius/dilation, row-major ties, `-inf` maximum,
top-left output for empty windows, sparse query bounds guard, current CUDA stream
and device guard, tensor/launch checks, and selectable block size 16 or 128.
The unrelated official iterative pointmap projection kernel is not used.

The supported schedules are `(12,1), (8,1), (4,1), (8,2), (4,2),
(3,1), (2,1), (1,1), (0,1)`. Non-CUDA reference backends support dilation 1.
The existing geometric admission margin remains ±12 pixels, matching the
restored experiment; the schedule controls descriptor refinement. Configurations
that omit the new keys retain radius/dilation 12/1. A scoped context restores
the caller's schedule after completion or an exception.

Re-export startup caches after upgrading code or checkpoints.

## Validation and reproduction

Run the repository tests on a CUDA host:

```bash
python -m unittest discover -s tests -v
python scripts/validate_mast3r_search.py \
  --captures /path/to/captured_matching_inputs \
  --reference-adapter /path/to/measured/official_adapter.py \
  --output /path/to/adapter_equivalence.json
```

For a controlled scene pair, keep the model, images, random seeds, all three
acceleration options, and FFS 8/4 fixed. Use `matching_backend: "triton"` in one
config and `matching_backend: "mast3r_fp16"` in the other:

```bash
python scripts/benchmark_loop_acceleration.py --variant all \
  --config /path/to/triton.json --output /path/to/reference
python scripts/benchmark_loop_acceleration.py --variant all \
  --config /path/to/mast3r_fp16.json --output /path/to/candidate
python scripts/benchmark_accel.py --output /path/to/candidate \
  --reference /path/to/reference --gt /path/to/inputs.npz
```

The warmed benchmark records disjoint compute stages in `EXECUTION.json`.
Matching time is tracking `build_seconds` plus `loop/factor_build` wall time.
Loop inference and loop factor construction are nested in loop proposal; do not
add them again to the compute sum. Total reconstruction wall time also includes
export and filesystem variation. GT is read only by the scoring command.

## Integrated result on 6c84bcb (2026-11-05)

The original commit and integrated version ran serially on one A800-SXM4-80GB,
with the same 150 timestamps from EgoPro scene
`01d27f3f-756a-4751-a52c-15904aa129c1`. Both use three history + thirteen new
timestamps, Pi32 matching, Mask step 300000, MANO step 180000, all three runtime
accelerations and FFS 8/4. The fresh baseline exactly reproduces the previous
6c84bcb trajectory, hand arrays, keyframes and loop receipts.

| Metric | 6c84bcb / Triton | Integrated CUDA FP16 |
| --- | ---: | ---: |
| Tracking matching (s) | 63.57 | 45.96 |
| Loop matching (s) | 23.28 | 17.31 |
| Total matching (s) | 86.85 | 63.28 |
| Core compute (s) | 149.46 | 125.84 |
| Reconstruction wall (s) | 190.09 | 169.95 |
| SE(3) ATE RMSE (cm) | 1.7942 | 1.7764 |
| Sim(3) ATE RMSE (cm) | 1.7084 | 1.6911 |
| Keyframes | 75 | 75 |
| Graph edges | 2078 | 2078 |
| Applied loop edges | 120 | 120 |

Matching time decreases **27.1%** (1.37x throughput) and warmed
core compute time decreases **15.8%**. ATE is slightly lower on this
scene. This is one paired measurement, not a multi-scene accuracy or speed claim.

All 67 tests pass with no skips. Across two real captures (347,417 queries), the
integrated FP16 and FP32 backends produce exactly the same coordinates and scores
as the previously measured adapters. GT frame IDs and timestamps align in both
full runs. Both retain the same keyframes, inference windows, local pair topology
and accepted loop pairs. Camera-space hands are unchanged; world-space hand
exports agree with the optimized trajectory. Factor hashes differ, as expected
for FP16 coordinate selection.

The existing quality gate passes: SE(3) ATE within +2%, P95 translation within +5%,
RPE within the existing +5% plus 0.01 tolerance (cm / degree), unchanged hand
validity, and consistent world export. The integration gate additionally checks
that matching and warmed compute time improve, both runs contain all 150 frames,
all prior acceleration options remain enabled, and FFS remains 8/4.

Detailed measurements and checks: [mast3r_matching_results.json](mast3r_matching_results.json).
The single-scene numbers above supersede the exploratory radius-12 result on
older commit `51de09e`; they should not be mixed with that timing protocol.
