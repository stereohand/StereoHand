# Model assets

Set paths in `configs/reconstruct.json`. Repository code and learned assets are separate.

| Component | Required source and asset |
|---|---|
| Pi3 | [Pi3 source](https://github.com/yyfz/Pi3) and the Pi3 `model.safetensors` matching the trained hand checkpoints |
| Fast FoundationStereo | [Fast-FoundationStereo source](https://github.com/NVlabs/Fast-FoundationStereo) and `model_best_bp2_serialize.pth` |
| WiLoR | [WiLoR source](https://github.com/rolpotamias/WiLoR), model YAML, `wilor_final.ckpt`, and MANO right/left assets under `mano_data/` |
| LingBot-Map | [LingBot-Map source](https://github.com/Robbyant/lingbot-map); the hand detection scaffold uses its DPT implementation |
| Mask/MANO | Complete initial state plus trained delta for each branch, or matching complete checkpoints. The default uses temporal Mask step 30000 and MANO step 85000; the non-temporal config uses Mask 300000 and MANO 180000 |
| Dense matching | Pi3 matching state containing `correspond_decoder` and `correspond_head`; validated internal name `pi32` |
| Retrieval | DINOv2 source containing `hubconf.py`, and the M3 SALAD `dino_salad.ckpt` |

The runtime loads initial states, overlays the branch updates, then loads strictly. It checks that the Mask and MANO frozen modules are identical and that the matching backbone differs only in its register token. The hand token is retained. Checkpoints must come from the corresponding trusted training runs because the original Fast FoundationStereo asset contains a serialized model object.

The example paths describe the required layout. StereoHand Mask/MANO weights are supplied separately. Existing cluster configurations can also supply `hand_config` (YAML) and `backbone_config` (JSON) instead of inline `hand` and `backbones` objects.

## Hand checkpoint layout

| Configuration | Initial states | Branch updates |
|---|---|---|
| Temporal (default) | `stereohand/temporal/{mask,mano}_initial.pt` | `mask_30000.pt`, `mano_85000.pt` in the same directory |
| Non-temporal | Paths in `configs/reconstruct.non_temporal.json` | Mask 300k, MANO 180k |

Temporal initial states already incorporate the preceding non-temporal training.
Each initial state and delta must be used as a matching pair. All paths are
relative to `STEREOHAND_ASSETS`; copying a delta alone is insufficient.
