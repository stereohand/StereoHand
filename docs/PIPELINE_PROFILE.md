# Pipeline timing and next acceleration targets

Measured on 2026-11-05 from commit `75dcde199f8d21c7288f676a67a155d074873e04`
on an independently scheduled A800 80 GB. The 150-frame EgoPro sequence uses
378x518 stereo images, 3 historical + 13 new timestamps, Mask 300k, MANO 180k
and Pi32 matching. All 28 tests passed on this worker before profiling.

The complete run took **331.13 s**, including model loading, online SLAM, raw
exports, whole-sequence beta alignment and SG5. Rendering and the custom BA
extension compilation are excluded. Lazy first-use model/kernel overhead and
profiler overhead are included. Dataset-adapter initialization before the
reconstruction call took another 0.45 s.

The trajectory and raw camera-space MANO joints are exactly equal to the
previous CUDA regression on this sequence. Hand validity and all 75 keyframes
are unchanged. SE(3) ATE is 1.79418 cm; translation RPE is 0.74007 cm.
Comparison with the original solver, including its slightly better RPE, is in
[CUDA_ACCELERATION.md](CUDA_ACCELERATION.md).

## Whole-run wall time

These rows partition the reconstruction total; nested measurements below
must not be added to this table.

| Stage | Seconds | Share |
|---|---:|---:|
| Model construction, checkpoint loading and compatibility checks | 56.24 | 17.0% |
| SALAD loading | 1.71 | 0.5% |
| Tracking image loading and batch assembly | 3.85 | 1.2% |
| Tracking model inference, 12 windows | 44.84 | 13.5% |
| Tracking matching, factor construction and selection | 124.21 | 37.5% |
| Local BA, 12 windows | 1.39 | 0.4% |
| Global BA, 74 calls | 16.54 | 5.0% |
| Loop retrieval and verification, 74 queries | 79.22 | 23.9% |
| Hand copies to CPU | 0.13 | <0.1% |
| Raw hand NPZ export | 0.78 | 0.2% |
| Beta + SG5 and refined export | 1.22 | 0.4% |
| Remaining bookkeeping and output | 0.99 | 0.3% |
| **Total** | **331.13** | **100%** |

The numerical beta/SG5 calculation itself takes 0.32 s; the 1.22 s row includes
loading and writing its exports. The first 57.95 s of model/SALAD initialization
can be amortized across sequences by keeping models resident.

## Where the large stages spend time

Tracking factor construction takes 122.98 s; keyframe selection takes 0.36 s.
The tracking search calls account for 102.76 s of CUDA-event elapsed time,
with stereo-consistency gating at 3.48 s. There are 5,674 candidate directed
factors and 11,348 forward/reverse search calls across the 12 windows. The
remaining build time includes projection, indexing, filtering, transfers,
launch overhead and assembly; it is not solely CPU/GPU synchronization.

Within the 79.22 s loop stage:

| Operation | Seconds |
|---|---:|
| Extra model inference, 62 calls | 41.28 |
| Factor construction, 62 calls | 24.85 |
| Two-eye/bidirectional PnP verification, 183 candidate pairs | 8.76 |
| SALAD inference and retrieval | 0.75 |
| Cached image assembly | 0.06 |
| Conversion, filtering and other loop bookkeeping | 3.52 |

The model's CUDA-event breakdown is below. These are inclusive stream times
and include launch/idle gaps; they are useful for attribution, not isolated
kernel benchmarks. They are children of the inference times above.

| Model component | Tracking seconds | Loop seconds |
|---|---:|---:|
| FFS, including both stereo directions | 22.63 | 24.27 |
| Pi3 single-image encoder | 1.53 | 2.12 |
| Pi3 joint multi-view decoder | 8.49 | 7.63 |
| Matching decoder + head | 1.46 | 2.10 |
| Mask fusion + head branch | 1.24 | 2.62 |
| MANO fusion + head branch | 7.39 | 0.00 |
| Camera decoder + head | 1.07 | 0.83 |
| Point decoder + head | 0.50 | 0.79 |

## Next changes, in priority order

1. **Construct matching factors on demand.** A 16-timestamp window currently
   builds 512 directed factors before selection. Evaluate the current reference
   pairs needed for keyframe decisions first, then the required local and new
   global edges. Preserve both-eye and cycle checks, canonical pointmaps and
   the selection order. Avoid recomputing graph edges that are already stored
   when they are not needed by local tracking or selection. Compare selected
   factor hashes, keyframes and trajectory before enabling this path.
2. **Cache frame-local FFS outputs.** Tracking visits 183 stereo pairs and loops
   visit 245, but only 150 unique pairs exist: 278 of 428 pair visits repeat.
   FFS currently executes 856 directional passes. A complete cache would
   reduce this to 300 passes. Cache disparity, confidence and patch-aligned
   geometry with a bounded memory budget, keyed by image identity, calibration,
   support mask, resolution and checkpoint. Saving 65% of visits does not imply
   a 65% end-to-end speedup; the repeated steady-state FFS work is roughly
   27 s in this measurement, before cache costs.
3. **Fuse matching preparation and filtering on GPU.** Search already uses
   Triton. Consolidate projection, gathers, eligibility masks and compaction;
   remove unused C/Q/FFS audit arrays from the production path. Dynamic boolean
   indexing and nonzero-style operations can synchronize host and device
   ([PyTorch documentation](https://docs.pytorch.org/docs/stable/generated/torch.nonzero.html),
   [PyTorch sync analysis](https://docs.pytorch.org/devlogs/eager/2026-08-11-hidden-h2d-sync/)).
   A fixed-capacity buffer with a device count can avoid repeated compaction,
   but the matcher must explicitly respect that count and preserve tie order.
4. **Keep loop filtering and full inlier projection on GPU.** Currently the
   whole factor batch moves to CPU before canonical-geometry conversion and
   verification. Keep it resident and copy only the at-most-4,096 PnP samples
   per direction to OpenCV. Return the small transform for full GPU reprojection
   and coverage checks. Retain the original acceptance thresholds and test
   numerical boundary cases before adopting this change.
5. **Reuse independent image encoding and initialization.** Pi3 encoder time
   totals only 3.65 s here, so its cache is a smaller target than FFS. Joint
   decoder features and matching descriptors depend on window context and
   cannot be reused as frame-local results. Consolidating verified inference
   weights and running a persistent worker addresses the 57.95 s startup.

Further BA fusion, CUDA RoPE, model compilation and batched FFS are secondary
experiments. The current environment reports the PyTorch RoPE fallback, but
its isolated cost has not been measured. FFS batching must keep each stereo
pair's cost volume independent. A less frequent global-BA schedule remains
opt-in because the earlier experiment saved only about 11 s and changed RPE.

Only the already validated CUDA BA/caching path is enabled by this release.
The five changes above are optimization targets, not measured additional gains.

## Reproduce

```bash
python scripts/profile_pipeline.py \
  --config /path/to/reconstruct.json \
  --output outputs/profile_sequence \
  --frames 150
```

Use `--no-refinement` for the raw-hand timing protocol. `PROFILE.json` records
synchronized wall stages, nested CUDA events and inference frame identities.
Run on an otherwise unoccupied GPU. [Machine-readable measurements](pipeline_profile.json)
include the source commit and completed cluster-job receipt.
