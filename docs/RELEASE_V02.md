# StereoHand v0.2 validation — 2026-11-09

The integration combines the restored core/auxiliary VSLAM policy with temporal
hand-head training and inference code. It makes Matching 3/1 a reconstruction
configuration, then adds the selected InfiniHand CUDA beta+SG5 subset.

## Fixed protocol

- EgoPro Align Chairs, scene `01d27f3f-756a-4751-a52c-15904aa129c1`, 150 stereo timestamps.
- 378×518 per eye; calibrated metric stereo rig; MANO left basis B.
- Matching radius/dilation 3/1; 3 history + 13 new timestamps; core/auxiliary graph.
- Non-temporal MANO 180k / Mask 300k and temporal MANO 85k / Mask 30k snapshots.
- Pi3 matching `pi32`, hand register token retained, predicted masks and boxes.
- Separate single-GPU runs on A800-SXM4-80GB. GT is used only by scoring.

Both complete release runs reproduce their corresponding pre-merge reference:

| Check | Non-temporal | Temporal |
|---|---:|---:|
| SE(3) ATE RMSE | 1.613247 cm | 1.613247 cm |
| Consecutive RPE translation RMSE | 0.762898 cm | 0.762898 cm |
| Consecutive RPE rotation RMSE | 0.397682° | 0.397682° |
| Trajectory and raw camera/world hands | Exact | Exact |
| Refined camera arrays, max absolute delta | 5.96e-8 | 5.96e-8 |
| Refined world arrays, max absolute delta | 5.98e-8 | 7.54e-8 |
| Local matching factors | Exact | Exact |
| Keyframes, retrieval checks and graph | Exact | Exact |

Each graph has 13 core and 76 auxiliary nodes, with 12 global BA calls.
There are 12 shared tracking decodes **plus 12 retrieval geometry decodes**.
The graph audit passes for both runs. Hand validity and final-pose world export
are also checked. Refined arrays use absolute tolerance 2e-6; trajectory and
raw arrays require exact equality.

## Timing boundaries

| Measurement | Non-temporal | Temporal |
|---|---:|---:|
| Warmed core computation | 41.47 s | 41.56 s |
| Warmed reconstruction including export/refinement | 48.65 s | 48.64 s |

Core computation sums disjoint neural, matching and BA stages. It excludes
model loading, graph capture, file I/O, final refinement/export and uninstrumented
bookkeeping. The second row includes reconstruction bookkeeping and outputs,
but still excludes earlier model loading, input warmup and rendering. These
single runs establish integration parity, not an overall speed improvement.

The isolated beta+SG5 benchmark uses three warmed repeats and alternating CPU/GPU
order. CUDA reduces 150-frame refinement from 154.58–176.10 ms to 27.94–31.03 ms
(5.53–5.68×); see [GPU_POSTPROCESS.md](GPU_POSTPROCESS.md).

## Tests and artifacts

- 89 unittest cases pass on the GPU host, including CUDA BA/matching and refinement.
- 10 temporal training tests pass, including finite gradients, missing-slot rules,
  mask visibility and production loss-objective integration.
- The package wheel builds as `stereohand-0.2.0`; MANO/training modules and CUDA
  source files are present. Portable training templates resolve successfully.
- [Machine-readable integration results](release_v02_results.json) record parity,
  graph counts, trajectory metrics and all refinement timing repeats.

The README hand-accuracy table comes from the preceding comparison using these
same saved snapshots and input/scoring boundaries: 247 GT-valid hand instances,
235 acceleration triples, a shared camera-center SE(3) alignment, and no
per-hand or scale fitting. This prepared scene is a regression sequence, not a
held-out benchmark. Its raw hand arrays are reproduced exactly by v0.2.
