# Window keyframe ablation, 2026-11-06

Two policies on the e7a5f12 baseline plus valid-static coverage normalization:

- A (`all`): every selected keyframe enters history and the persistent graph.
- B (`window_last`): only the latest selected keyframe in each window enters
  history and the persistent graph. No promotion occurs for an empty selection.
  Other selected keyframes retain their existing local tracking constraints.

Loop detection is disabled in both policies. No extra nearest-two keyframe
edges are added. Global BA retains its per-persistent-keyframe trigger. Local
frames are stored relative to a persistent anchor so global pose updates still
propagate to their exports. History uses only persistent keyframes.

Sixteen independent single-GPU jobs: A/B x 3/13 or 4/12 x thresholds
0.10/0.20/0.25/0.33. Fixed 150 stereo timestamps, FFS 8/4 and MASt3R FP16
radius-12 matching. Input reads, output writes, loading and warm-up are excluded
from reported instrumented compute time. Warm-up follows tracking shapes; no
loop warm-up is executed. Each job runs coverage and graph-policy unit tests
before inference and validates promotion/history and zero loop calls afterward.

Remote experiment root:
`outputs/window_keyframes_ablation`

Code: `noloop_code`; configurations: `noloop_configs`; outputs: `noloop_results`;
logs and exit status: `noloop_logs`; submission receipts: `NOLOOP_SUBMISSIONS.json`.
The legacy loop-enabled reference is scored for context; A versus B at matched
threshold/history settings is the primary comparison for this experiment.
