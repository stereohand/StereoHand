# StereoHand VSLAM acceleration candidate

This independent checkout starts from the released StereoHand integration. The
original release tree and historical results are preserved. `ACCEL_BASELINE.json`
records the source snapshot. No model checkpoint, matching search radius,
confidence gate, keyframe threshold or observation subsampling is changed.

## Runtime options

Add these fields to the reconstruction JSON:

```json
{
  "ba_backend": "cuda",
  "local_ba_backend": "cuda",
  "global_ba_policy": "keyframe",
  "gpu_factor_cache_gib": 8,
  "audit_factor_hashes": false
}
```

`ba_backend: torch` selects the preserved reference solver. CUDA failures are
reported rather than silently falling back. CUDA requires a compatible toolkit,
C++ compiler and Ninja (`pip install '.[cuda]'`). The extension compiles once
before reconstruction timing; a prebuilt wheel of the Python package includes
the `.cu` source. Set `TORCH_EXTENSIONS_DIR` to a writable build cache.

`local_ba_backend` optionally overrides the local solver; the global solver uses
`ba_backend`. Setting the local override to `torch` still executes that solver
on GPU, with its original per-edge operations and convergence decisions.

`keyframe` preserves the original global optimization schedule.
`window_or_loop` is a separate scheduling experiment: run global optimization
when a verified loop is added or the last selected keyframe of a window arrives.
Loop retrieval and verification still run at every selected keyframe. This
option changes the optimization path and must be evaluated independently.

`audit_factor_hashes` copies selected observations to CPU to compute regression
hashes. Keep it enabled for correspondence audits and disabled for throughput.
`gpu_factor_cache_gib` bounds GPU storage of historical factors; further factors
are stored on CPU. It does not bound model memory or transient solve allocations.

## Changes

- Fused CUDA projection, analytic Jacobian, Huber IRLS and FP64 normal-equation
  reduction. Full per-observation Jacobian tensors are never materialized.
- Eight independent edge derivatives replace duplicate source/target pose
  columns. Same-time stereo pose terms cancel before global assembly.
- Per-tile/per-edge reductions have fixed order. Global FP64 index accumulation
  and floating-point operation order can differ from the reference; this is
  numerical equivalence, not bitwise equality.
- Batched pose/scale updates and device-side step clipping; `solve_ex` avoids
  its synchronous error check. Cost/cheirality acceptance remains transactional.
- Tracking factors, gates and motion masks stay on GPU. Historical factors are
  uploaded on insertion, and final keyframe poses are copied back in one batch.
- Removed an unused audit transfer. Loop verification skips the MANO forward
  branch; PnP verification still uses CPU and retains its original algorithm.

## Validation

Run `python -m unittest discover -s tests -v` on a CUDA machine. Tests cover
reference equations, a rotated stereo rig, known-pose recovery, active-window
anchors, disconnected components, cheirality, cache budgets and loop rollback.

`scripts/benchmark_accel.py` supports capturing a real first-window problem,
replaying both solvers on identical factors, full-sequence execution and scoring
against an existing trajectory. The checkpoint/input configuration is external;
no credentials or weights are included in this candidate.

The first real EgoPro replay contains 10,742,479 observations. Three synchronized
repeats gave reference median 3.1564 s and CUDA median 0.07787 s (40.53x). Maximum
camera-center difference was 0.001206 mm. This is a local BA measurement, not an
end-to-end speedup. Full-scene validation follows below.

## First 150-frame results (A800 80 GB)

Same EgoPro sequence `01d27f3f-756a-4751-a52c-15904aa129c1`, 378x518 stereo input,
3 history + 13 new frames, mask step 300000, MANO step 180000, Pi32 matching.
No render or hand refinement is included. Baseline timing is the existing run;
the fixed-factor replay above is a same-session three-repeat solver comparison.

| Variant | Total seconds | Global solves | SE3 ATE cm | RPE translation cm |
|---|---:|---:|---:|---:|
| Original integration | 1202.24 | 74 | 1.80184 | 0.69977 |
| CUDA + GPU caching | 332.58 | 74 | 1.79418 | 0.74007 |
| CUDA + window/loop schedule | 321.15 | 23 | 1.80024 | 0.74325 |
| CUDA global + reference GPU local | 378.35 | 74 | 1.83676 | 0.70993 |

The first CUDA run keeps all 75 keyframes, all inference windows, and all local
factor hashes identical. Camera-space MANO joints are exactly unchanged; world
hands are recomposed from the optimized camera trajectory. Global solver time
falls from 787.76 s to 16.70 s. Peak allocated GPU memory rises from about 16.89
to 18.96 GiB because factors remain resident.

Local convergence/fallback decisions differ in four windows under CUDA
floating-point arithmetic. ATE improves slightly, but adjacent-frame RPE
translation increases by 0.403 mm and maximum unaligned camera-center difference
is 19.10 mm. Therefore the acceleration is not described as trajectory-identical.
The reduced-frequency schedule is opt-in: it saves only another 11 s in this run
and does not improve RPE.

The selected default is CUDA local/global BA with the original keyframe
schedule. It has the best ATE among these candidates and is 3.61x faster than
the baseline. The mixed solver is retained through `local_ba_backend: torch`:
its RPE is closer to baseline, but it is slower and has slightly higher ATE.
All three candidates preserve keyframes, inference windows, local observation
hashes, camera-space MANO joints and hand validity. World-space hand exports
were checked against the final camera trajectories. These are one 150-frame
sequence results, not a multi-sequence accuracy claim.

28 tests pass on the A800, including the CUDA kernel and GPU cache tests. The
CUDA source was verified inside the built wheel. Detailed receipts are in
`reports/{full_cuda,full_schedule,full_hybrid}/VALIDATION.json` and
`reports/real_replay/REPLAY.json` in the benchmark checkout.
