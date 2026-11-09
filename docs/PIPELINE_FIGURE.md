# Pipeline figure

Generated with the built-in image generation API on 2026-11-09, then corrected against the implemented data flow.

## Initial prompt

Use case: scientific-educational.
Asset type: a publication-quality pipeline figure for the StereoHand research code README.
Create a crisp landscape scientific architecture diagram, high resolution, approximately 2.3:1 aspect ratio, white background, restrained blue/teal/purple/orange palette, clean sans-serif typography, thin precise arrows, generous spacing. This must illustrate the implementation below accurately, not imaginary results. Use stylized stereo image stacks and small hand mesh/skeleton icons, no photorealistic benchmark results. All visible text should be concise English and readable.

Title: "StereoHand: Stereo Hand Motion and Metric Visual SLAM"

Layout: left-to-right flow with a shared central backbone and two clearly separated output branches.
LEFT: a small stereo video image-stack icon labelled "Calibrated stereo video". Under it, calibration label "K_L, K_R, T_RL". Arrow to "Window selection" with small subtitle "Current core + SALAD Top-2 history + 13 new frames". Small annotation "N stereo timestamps → 2N images".
CENTER: large blue module "Shared Pi3" containing "Image encoder" then "Joint multi-view decoder". Subtitle "One tracking decode per window". Show the retained hand register tokens as a few small colored token squares. In parallel below, a green module "Fast FoundationStereo" with output label "Disparity + geometry". Its output and Pi3 multi-scale features join in "Stereo feature fusion".

TOP HAND BRANCH, purple: fused features feed two separate trained boxes labelled "Mask head" and "MANO head". Mask output guides the MANO crop. MANO head output: "Camera-space hands". Then a small OPTIONAL box "Sequence β + SG5". Arrow to the final far-right output "World-space hand motion", shown as two mesh hands along short motion trails.

BOTTOM VSLAM BRANCH, orange: Pi3 also outputs "Matching descriptors" and "Camera poses + pointmaps". Those, together with the known calibrated stereo rig, feed "Geometric initialization". Then "Dense matching" with three compact labels on separate lines:
"L_i ↔ L_j"
"R_i ↔ R_j"
"L_t ↔ R_t"
Next "Local rig BA", then "Core + auxiliary graph", then "Global BA". Final output "Metric camera trajectory", connected to the far-right world-space hands together with the camera-space MANO branch. Under world-space hands write the short equation "X_world = T_world,left X_left".
Indicate "Stereo consistency + motion filtering" beside dense matching. Do not draw the hand mask as a BA rejection gate; current SLAM uses matching-derived motion filtering.

BELOW GLOBAL GRAPH: an outlined retrieval box "SALAD core retrieval" and "Extra Pi3 geometry decode + two-eye PnP". A verified-edge arrow goes from this box to the global graph/BA, and a thin feedback arrow labelled "Next history" returns to Window selection. This extra retrieval decode is distinct from the shared tracking decode and MUST be visible. Global BA also propagates pose corrections to ordinary frames and the final hand export.

A narrow detached bottom strip, dashed border, labelled "Training only", with two grouped labels:
"MANO: frame losses + β / velocity / acceleration / SO(3)"
"Mask: BCE / Dice + surface-warp consistency"
Do not connect ground truth into inference or BA.

Footer: "Default input: 378 × 518 per eye · 3 history + 13 new timestamps · 32 images per full tracking window"

Avoid: Gaussian splatting, a mapper, fake accuracy numbers, watermark, tiny text, decorative clutter, crossing arrows, claims of zero extra Pi3 inference. Use arrow direction accurately.

## Arrow correction prompt

Edit this scientific pipeline diagram, preserving its typography, colors, title, major module labels, hand illustrations and overall composition. Correct the DATAFLOW ARROWS; several current connectors are wrong. It is acceptable to slightly reposition the central modules and widen whitespace to achieve clear, unambiguous connections.

Required exact wiring:
1. Window selection independently feeds BOTH Shared Pi3 and Fast FoundationStereo. DELETE the arrow descending from Pi3 Image encoder into Fast FoundationStereo. These are parallel independent networks.
2. Pi3 Joint multi-view decoder feeds Multi-scale features, Matching descriptors, and Camera poses + pointmaps. Fast FoundationStereo must NOT feed Matching descriptors or Camera poses + pointmaps; remove any line that suggests that connection.
3. Fast FoundationStereo's Disparity + geometry output AND Pi3 Multi-scale features BOTH feed Stereo feature fusion.
4. Stereo feature fusion feeds BOTH Mask head and MANO head. DELETE the current direct Multi-scale features-to-heads bypass. The Mask head still guides the MANO crop. Crucially there must be visible arrows FROM Stereo feature fusion TO the two hand heads.
5. DELETE the arrow FROM Stereo feature fusion TO Geometric initialization. Instead Geometric initialization receives ONLY Camera poses + pointmaps and the calibrated K_L, K_R, T_RL. Matching descriptors should feed Dense matching directly.
6. Geometric initialization feeds Dense matching. The downstream dense matching -> local rig BA -> core + auxiliary graph -> global BA -> metric camera trajectory is correct and should stay.
7. Keep the separate SALAD retrieval / extra Pi3 geometry decode / two-eye PnP box and its verified-edge connection and next-history feedback.
8. The World-space hand motion output receives camera-space hands (through optional beta+SG5) AND Metric camera trajectory. Remove the extra unlabeled direct arrow from the outer hand-branch bounding box into World-space hand motion.

Prioritize scientific correctness over retaining exact box locations. The four central lanes may be re-laid-out to prevent ambiguous crossings. All connections need arrowheads at the true destination. Preserve the 378×518, 3+13, 32-image footer and the training-only strip. White background, high-resolution readable academic figure.
