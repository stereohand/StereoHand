# Core and auxiliary keyframes

This is the v0.2 default tracking and global-graph policy.

## Window and graph policy

1. Use the existing valid-static coverage selector to choose local keyframes.
   The final selected keyframe in each window becomes its **core keyframe**;
   the other selected keyframes become **auxiliary keyframes**. Frame 0 is the
   bootstrap core. A window with no selected keyframes keeps the previous core.
2. Retain **all** selected keyframes as absolute pose nodes in the global BA
   graph, with each node's stereo factors. Connect the chronological keyframe
   chain, including the final auxiliary-to-core link. Auxiliary frames create
   no non-adjacent temporal or retrieval edges.
3. After the local window completes, compute SALAD on the core's left RGB image.
   Compare its normalized descriptor by cosine similarity against **earlier
   cores only**. Keep the highest `n_his - 1` scores without recent-frame
   exclusion. Ties use insertion order. With insufficient history, use all
   available cores without repeating frames.
4. The next tracking window uses `[current_core, top_core_1, ...]` followed by
   the next `n_new` timestamps. The first item remains the tracking anchor;
   retrieved history is similarity-ordered, not time-ordered.
5. Build the current-core-to-retrieved-core constraints using existing dense
   matching, bidirectional two-eye PnP and rig consistency checks. The selected
   candidates share one additional Pi3 geometry decode. SALAD scores select
   frames; they are not BA measurements. Rejected pairs are recorded and do not
   add factors. Retrieval candidates still supply the requested Top-K history.
6. Run global BA once per new core, after the window's auxiliary nodes, core
   node, temporal chain and verified retrieval edges have been inserted.
   An unsuccessful retrieval-edge solve rolls those additions back and retries
   the temporal graph through the existing transactional path.
7. Ordinary frames are not global graph nodes. Each stores only its relative
   transform to the most recent selected keyframe. World poses are composed as
   `T_world_frame = T_world_keyframe @ T_keyframe_frame`, so BA corrections
   propagate to ordinary frames and final world-space MANO export.

The fixed stereo rig and BA residuals/solver remain unchanged. The current
solver optimizes rig SE(3) poses and per-eye pointmap log-scales.

## Configuration

The default `configs/reconstruct.json` selects this policy:

```json
{
  "keyframe_topology": "core_aux",
  "keyframe_persistence": "all",
  "keyframe_denominator": "valid_static",
  "keyframe_threshold": 0.333,
  "n_his": 3,
  "n_new": 13,
  "global_ba_policy": "window",
  "loop": false
}
```

`loop: false` disables the old independent per-keyframe loop detector. Core
SALAD retrieval is always enabled by `keyframe_topology: core_aux` and requires
the existing `salad_checkpoint` and `model.dinov2_repo` assets. Total timestamps
per tracking decode remain at most 16. Core retrieval also works with
`n_his: 1`: the temporal keyframe graph and global BA remain enabled, with no
retrieved history neighbors. The default 3+13 layout is unchanged.

Use the existing reconstruction CLI and a fresh output directory. The inherited
`dense` topology is still available for a controlled comparison.

## Receipts

- `core_keyframes.json` and `auxiliary_keyframes.json`: the two graph roles.
- `core_retrieval.jsonl`: SALAD candidates/scores, PnP checks and rollback results.
- `windows.jsonl`: input history, selected core/auxiliary frames and next history.
- `graph_edges.json`: retained directed eye factors, kinds and observation counts.
- `poses.json`: absolute keyframe poses and ordinary-frame relative bindings.
- `global.jsonl`: per-window global optimization receipts.

## Validation

Run `python scripts/validate_core_aux.py --report reports/core_aux_cpu.json`.
The suite checks ranking versus recency, ties, short history, sparse graph
topology, both eager/lazy reconstruction controllers, windows with no new
keyframe, geometric rejection, actual PnP, numerical BA and final pose export.
Controller tests inject neural/measurement fixtures; they do not measure model
accuracy. The standalone numerical graph test executes the real CPU BA solver.
CUDA coverage checks run only when CUDA is available.

The restored policy was evaluated on the 150-frame EgoPro Align Chairs scene.
Matching radius/dilation 3/1 with 3+13 timestamps gives 1.613 cm SE(3) ATE RMSE,
13 core nodes, 76 auxiliary nodes and 12 global BA calls. The 12 tracking decodes
and 12 retrieval geometry decodes are counted separately.
See [v0.2 integration validation](RELEASE_V02.md).
