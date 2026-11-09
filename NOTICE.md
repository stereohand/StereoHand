# Source attribution

StereoHand combines its stereo hand prediction code with the verified M3-derived SLAM v1 implementation.

- M3: https://github.com/InternRobotics/M3 , source commit `59d4b0cc7a6e29ffac32af5fdc1a870b0766add7`. Dense correspondence head and projection helper are retained in `stereohand/slam/third_party/`; the correspondence head preserves its Naver CC BY-NC-SA 4.0 header.
- InfiniHand: https://github.com/infinihand/InfiniHand . Hand-model/training components are under `vendor/infinihand`. Offline refinement is adapted from commit `d95dd6c3de1fcf53d94dc36ba48871fd51b8dc9b` with explicit stereo MANO basis handling and ablation controls.
- SALAD: https://github.com/serizba/salad . The M3-packaged DINOv2 backbone wrapper and SALAD aggregator retain their source comments; the aggregator includes its OpenGlue Sinkhorn attribution.
- Pi3, Fast FoundationStereo, LingBot-Map and WiLoR are external runtime dependencies described in `docs/ASSETS.md`; their code and model terms remain applicable.
- MANO: https://mano.is.tue.mpg.de/ . Model assets are obtained separately.
- MASt3R-SLAM: https://github.com/rmurai0610/MASt3R-SLAM , commit `e6f4e3d474fad0e11f561482012be864ba8c3f17`. `stereohand/slam/csrc/mast3r_refine.cu` adapts the official `refine_matches_kernel` to configurable dense factor search. Its CC BY-NC-SA 4.0 notice is retained in `stereohand/slam/csrc/mast3r_LICENSE.md`; changes and integration are documented in `docs/MAST3R_MATCHING.md`.

The frozen v1 baseline source is `c01bf7d2b6dcfca726a202fab195c15349a7d144`, with the verified left-image retrieval and two-eye loop verification overlay. This package removes machine-specific source imports and shares the hand/matching forward while retaining the solver and graph behavior.

- InfiniHand GPU refinement: commit `37e0a7d2c30f5fdda16af11bce67759c3b4b8f62`, `infinihand/_postprocess_gpu.py`. The SO(3) helpers and beta/SG5 batching approach are adapted in `stereohand/refinement/gpu.py`, retaining StereoHand's decoder, explicit left-hand basis and camera/world export conventions.
