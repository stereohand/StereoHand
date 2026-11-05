# Fast model startup

StereoHand can restore a previously verified local model snapshot. The first
export uses the original strict loader, including Mask/MANO backbone equality
and matching compatibility checks. It retains the hand register token. Later
starts skip module constructors, base-weight loading, checkpoint overlays and
full shared-backbone tensor comparisons.

```bash
python scripts/export_inference_cache.py \
  --config configs/reconstruct.json \
  --output outputs/model_cache

stereohand-reconstruct \
  --config outputs/model_cache/reconstruct.json \
  --output outputs/my_sequence
```

The export writes `modules.pt`, `manifest.json`, `PACKING.json` and a resolved
`reconstruct.json`. It includes all six inference components, persistent and
non-persistent buffers, module settings and the matching comparison token.
Mask, MANO and matching branches keep their original weights. No model
quantization, pruning, matching or BA changes are involved.

The cache is a trusted local PyTorch module snapshot, bound to the installed
source/runtime and original model assets. It is not a standalone distribution
of the upstream model sources. The original asset files remain in place.
The fast path checks configuration, asset size/change timestamps, package
versions, loaded project/upstream Python source content, and cache completeness.
These file-identity checks detect normal source/checkpoint replacement without
re-reading all weight bytes. They do not authenticate untrusted artifacts.
Changed weight-related model configurations, assets or code produce an explicit rebuild error.
Export to a new directory after such changes.
`model.tracking_acceleration` contains runtime-only options and is applied
after either loading path. Changing its switches or cache capacity starts an
empty stereo cache without invalidating the model snapshot. Upgrading to the
tracking-acceleration implementation changes source code and requires one
fresh export of an older snapshot.

`torch.load(mmap=True, map_location=device)` restores tensor storage directly
to the requested device without running module constructors. Dynamic MANO
wrapper imports are registered before restoring the model. No temporary
parameter initialization or second complete CPU tensor allocation is needed.
During export, frozen contiguous tensors are packed into aligned shared
storages by dtype. Tensor values, shapes, strides and shared parameter objects
are preserved; unusual layouts remain unchanged. This reduces thousands of
small storage reads and device transfers to a few large ones. Packing runs
once on the CPU, rather than on every inference start.
The cache contains the full model, including inactive parameters, to make exact
state comparison possible; it therefore uses additional disk space.

Set `model.inference_cache` to null or remove it to use the reference path.
`SUCCESS.json` records `model_startup`, including the selected backend and
startup stages. Dataset, BA, loop retrieval and hand postprocessing settings
continue to come from the reconstruction configuration. SALAD initialization
is separate from this cache.

## Verification

`tests/test_startup_cache.py` checks exact parameter/non-persistent-buffer
round trips and rejection of stale or incomplete caches.
`tests/test_startup_storage.py` checks packed values, layouts, shared parameters
and disjoint storage slices. To compare real
model outputs, run fresh processes on an unoccupied GPU:

```bash
python scripts/benchmark_startup.py --config configs/reconstruct.json \
  --output outputs/startup_reference --capture
python scripts/benchmark_startup.py --config outputs/model_cache/reconstruct.json \
  --output outputs/startup_cached --reference outputs/startup_reference
```

The benchmark records initialization wall time separately from the full state
audit and compares every returned tensor for N=16 tracking and N=4 loop
inference. `--timing-only` supports repeated startup measurements without
repeating the large tensor audit. Cache export is a one-time preparation cost,
excluded from subsequent startup timing. Filesystem cache state can affect
both reference and cached model loading.

## Measured startup

Measured on a single NVIDIA A800-SXM4-80GB with PyTorch 2.6.0+cu124,
using Mask step 300000, MANO step 180000 and Pi32 matching. Each measurement
starts a fresh Python process; CUDA context creation is outside the model
startup timer. The operating system's filesystem caches were not cleared.

| Loader | Model startup, seconds |
| --- | --- |
| Original strict loader, two runs | 58.11, 59.93 |
| Packed cache, first measured run | 12.55 |
| Packed cache, subsequent processes | 6.64, 6.52 |

The first packed run took 2.81 seconds for metadata checks/imports and 9.74
seconds for restoration/device transfer. In the subsequent runs, these took
2.63–2.82 and 3.81–3.89 seconds respectively. Filesystem cache effects account
for part of the variation; these are not cold-disk latency guarantees.

The snapshot is 8,077,345,510 bytes (7.52 GiB). It packs 3,383 tensors into
four dtype storages and leaves eight noncontiguous/empty tensors unchanged.
All 3,391 parameter/buffer fingerprints match the strict loader exactly.
All 56 returned tensors for N=16 with MANO and all 14 tensors for N=4 without
MANO match exactly. All 34 repository tests pass.

The complete 150-frame EgoPro regression also passes: all 59 arrays across
the trajectory and raw/refined camera/world MANO exports match exactly
(with corresponding NaNs treated as equal). Keyframes, poses, depth scales
and graph/protocol counts match, including 75 keyframes, 74 global BA calls
and 2,078 graph edges.

In that full run, model startup was 5.95 seconds versus 56.24 seconds in the
earlier profiled baseline. Complete instrumented wall time was 324.62 versus
331.15 seconds. Export-stage latency increased: raw hand export took 9.22
versus 0.78 seconds, and refinement plus export took 13.75 versus 1.22
seconds. These single full-sequence runs include filesystem latency and other
unprofiled overhead; startup speedup should not be extrapolated directly to
whole-pipeline speedup. All timing boundaries and correctness receipts are
included in [startup_results.json](startup_results.json).
