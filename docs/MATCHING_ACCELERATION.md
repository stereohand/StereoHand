# Tracking matching and keyframe selection

Tracking now constructs factors on demand with `matching_build: "lazy"`.
The default coverage backend is `keyframe_coverage_backend: "torch"`;
`"cuda"` enables the optional fused integer coverage kernel. Set
`matching_build: "eager"` to construct the complete candidate graph.

This integrates the supplied matching acceleration patch on top of the
startup cache and loop acceleration release `ea03644efea769f787882096188762cb714ab023`.
Loop matching retains its existing factor builder; the loop retrieval and
verification optimizations remain active.

## Construction and numerical behavior

Each joint network decode creates a fresh window-local `FactorCache`.
It reuses normalized descriptors, valid source points and source world
coordinates. It builds temporal factors for both eyes together so stereo
gating receives the same inputs as the original builder. Caches never cross
joint decoding windows.

Keyframe decisions remain sequential. The builder first supplies the current
reference-to-new-frame factors, then constructs the remaining local BA and
eligible global keyframe factors. Required factors are emitted in the
original candidate insertion order to preserve solver reduction order.
Descriptors, projections, search scores, thresholds, canonical pointmaps,
BA policies and model weights retain the reference arithmetic and settings.

The PyTorch coverage implementation uses integer target occupancy counts
instead of compacting and sorting pixels, and returns only two counts to
the CPU. The CUDA alternative fuses flags, stereo/motion filtering,
occupancy and counts. It uses integer atomics, groups duplicate targets
within a warp, and runs on the current CUDA stream. The existing CUDA
toolchain is used to compile it on first use.

## Validation commands

```bash
python -m unittest discover -s tests -v
python scripts/benchmark_coverage.py
python scripts/validate_matching.py --mode micro --config /path/to/config.json \
  --output outputs/matching_micro --repeats 5
```

The microbenchmark uses the same real 16-timestamp network output for both
builders. It compares all fields of all 512 factors, including reversed
request order, and checks selection decisions, motion masks and calibration.
The frozen factor and selector references are under `tests/reference_matching`.

For a complete 150-timestamp comparison, use a checkout of the pre-matching
release as the reference:

```bash
python scripts/validate_matching.py --mode full --variant reference \
  --reference-code /path/to/reference-checkout --config /path/to/config.json \
  --output outputs/reference
python scripts/validate_matching.py --mode full --variant lazy \
  --config /path/to/config.json --output outputs/lazy
python scripts/compare_matching_runs.py outputs/reference outputs/lazy
```

Add `--coverage-backend cuda` to the lazy full run to validate the CUDA
alternative. Both full runs enable local-factor byte audits. Pose metrics
can be computed separately with `scripts/benchmark_accel.py --reference ...
--output ... --gt ...`; GT is used only by evaluation.

For stage timing, `scripts/profile_pipeline.py` supports
`--matching-build`, `--coverage-backend` and `--audit-factor-hashes`.
In lazy mode, `tracking/tracking_build_and_selection` covers the complete
tracking matching stage, while `tracking/keyframe_selection` includes
on-demand factor requests and is nested inside it. These timings must not
be added together. Loop factor construction remains separately timed.

## Integrated validation (2026-11-05)

Single A800-SXM4-80GB, PyTorch 2.6.0+cu124, EgoPro scene
`01d27f3f-756a-4751-a52c-15904aa129c1`: 150 timestamps at 378×518,
3 history + 13 new frames, Pi32 matching, Mask 300000, MANO 180000,
CUDA local/global BA and keyframe-triggered global BA. The reference already
includes startup caching and loop acceleration. Runs execute serially on one GPU.

| Measurement | Reference | Lazy / Torch | Lazy / CUDA |
|---|---:|---:|---:|
| Tracking matching + selection (s) | 125.484 | 64.929 | 64.545 |
| Last frame processed, before final exports (s) | 280.128 | 218.164 | 218.043 |
| Complete profiled reconstruction, including exports (s) | 283.694 | 250.433 | 223.140 |
| Built tracking factors | 5674 | 2914 | 2914 |
| Tracking search calls | 11348 | 5828 | 5828 |

The default matching stage is 1.93× faster in this complete-scene pair.
The five-repeat N=16 microbenchmark median is 10.768 → 6.125 s (1.76×).
The two lazy runs take almost identical time through the last frame; their
complete-wall difference includes variable shared-filesystem export time and
does not establish a CUDA coverage speedup. Torch remains the default.

All 43 tests pass on CUDA. Both full candidates preserve all 59 trajectory
and raw/refined camera/world MANO arrays exactly (equal NaNs), all local-factor
byte hashes, keyframe decisions, inference windows, graph counts and loop
receipts excluding timings. Both retain 75 keyframes, 2078 graph edges,
74 global BA calls, 183 loop candidate checks, 30 verified pairs and 120 loop
edges. SE(3) ATE RMSE is 1.794180 cm; RPE is 0.740075 cm / 0.377576° for all
variants. The CUDA coverage operator also passes 35 inputs × 3 specifications
and a nondefault-stream check. Portable receipts are in
[`matching_acceleration_results.json`](matching_acceleration_results.json).
