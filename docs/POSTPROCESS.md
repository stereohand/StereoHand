# Controlled hand refinement

Source: InfiniHand commit [`d95dd6c`](https://github.com/infinihand/InfiniHand/tree/d95dd6c3de1fcf53d94dc36ba48871fd51b8dc9b), `postprocess.py`, `stabilize_shape.py`, and `_postprocess_raster.py`.

1. **Fixed beta:** estimate one shape per hand slot using median/MAD outlier rejection (3.5), then average retained estimates. Re-decode MANO with the wrist fixed. Short tracks use the upstream median fallback.
2. **Joint LSP depth:** search wrist z from 0.10 to 1.20 m in 5 mm steps, solving x/y from the network's own 2D joints and crop camera. Score the predicted mesh silhouette against the predicted mask with `I/(I + lambda*FP + FN)`, lambda 0.5. Dynamic programming uses the upstream timestamp-scaled depth penalty.
3. **SG5both:** five-frame quadratic smoothing of wrist translation and MANO rotations in local SO(3) tangents. Missing detections and large timestamp gaps split the sequence; missing hands are not filled.

The ablation exports six conditions: raw, beta, lsp, sg5, beta_lsp, all. This separates each operation from the cumulative pipeline. Every condition starts from the same inference, uses the same valid-hand set and final camera trajectory, and re-decodes vertices and joints from its own MANO parameters. GT is used only by the separate evaluation script.

StereoHand adds an explicit A/B MANO left-hand basis to the upstream decoder, captures LSP auxiliary tensors from the same shared forward, and preserves raw results. Original-parameter mesh reconstruction and original-depth LSP reconstruction must agree with the network before refinement. Refinement is optional and does not update SLAM poses.
