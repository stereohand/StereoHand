# Source attribution

StereoHand combines its stereo hand prediction code with the verified M3-derived SLAM v1 implementation.

- M3: https://github.com/InternRobotics/M3 , source commit `59d4b0cc7a6e29ffac32af5fdc1a870b0766add7`. Dense correspondence head and projection helper are retained in `stereohand/slam/third_party/`; the correspondence head preserves its Naver CC BY-NC-SA 4.0 header.
- InfiniHand: https://github.com/infinihand/InfiniHand . Hand-model/training components are under `vendor/infinihand`. Offline refinement is adapted from commit `d95dd6c3de1fcf53d94dc36ba48871fd51b8dc9b` with explicit stereo MANO basis handling and ablation controls.
- SALAD: https://github.com/serizba/salad . The M3-packaged DINOv2 backbone wrapper and SALAD aggregator retain their source comments; the aggregator includes its OpenGlue Sinkhorn attribution.
- Pi3, Fast FoundationStereo, LingBot-Map and WiLoR are external runtime dependencies described in `docs/ASSETS.md`; their code and model terms remain applicable.
- MANO: https://mano.is.tue.mpg.de/ . Model assets are obtained separately.

The frozen v1 baseline source is `c01bf7d2b6dcfca726a202fab195c15349a7d144`, with the verified left-image retrieval and two-eye loop verification overlay. This package removes machine-specific source imports and shares the hand/matching forward while retaining the solver and graph behavior.
