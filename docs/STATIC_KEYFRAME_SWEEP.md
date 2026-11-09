# Static-domain keyframe coverage

Baseline: e7a5f12. This candidate changes coverage normalization only; it retains
MASt3R FP16 matching, FFS 8/4, online projected descriptor motion detection,
BA gates and the three loop acceleration options.

For reference k and current frame f, let V be the full-image domain with valid
canonical metric geometry, finite XYZ and depth > 0.01m. Let D be the existing
online dynamic mask. Coverage denominators are separately |V_k \\ D_k| and
|V_f \\ D_f|. Matching gates and both domains restrict the numerator. Source
indices are unique by factor construction; target coverage is deduplicated.
The selector retains min(source coverage, target coverage) < threshold.
It uses the left-to-left factor with existing stereo gates; right image support
is already used by stereo matching gates. Pairwise overlap is not a denominator.

`keyframe_denominator: valid_static` is the candidate default. `full_image`
retains the old policy for controlled comparison. Zero domains produce zero
coverage, retain the old zero-match keyframe decision, and are explicitly
reported as `empty_static_domain`. No new support threshold or fallback policy
is mixed into this ablation. Initial reference motion is unknown and its mask
remains zero; feature disagreement is a motion proxy, not GT dynamic labeling.
Masks/counts stay on GPU; four integer values cross to CPU once per decision.
The same domains feed the existing CUDA coverage kernel and Torch path.

## Evaluation

Fixed EgoPro Align Chairs 150-timestamp sequence, same weights, calibration,
seed, inference window limits and A800 GPU type. GT is used only by the scorer.
Controls: full_image 0.333 and valid_static 0.333. Coarse search: 0.10 through
0.50 in increments of 0.10. Follow-up search uses 0.01 increments in the useful
quality/runtime interval identified from coarse results.

Report keyframes, SE3 ATE, RPE, P95 trajectory error, empty static domains and
stage execution times. Core time sums disjoint instrumented stages, including
runtime CPU/GPU transfers, excluding input reads, output saves, loading,
warm-up, final hand refinement and uninstrumented bookkeeping. It is not
end-to-end latency. Selection changes history inputs, so MANO outputs need not
remain identical. Pose acceptance uses the existing tolerance: ATE +2%, P95
+5%, and each RPE +5% plus 0.01 (cm / degrees). Report hand validity separately.
One scene supports a local tradeoff, not a dataset-wide optimal threshold.
