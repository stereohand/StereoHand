# Model assets

Set paths in `configs/reconstruct.json`. Repository code and learned assets are separate.

| Component | Required source and asset |
|---|---|
| Pi3 | [Pi3 source](https://github.com/yyfz/Pi3) and the Pi3 `model.safetensors` matching the trained hand checkpoints |
| Fast FoundationStereo | [Fast-FoundationStereo source](https://github.com/NVlabs/Fast-FoundationStereo) and `model_best_bp2_serialize.pth` |
| WiLoR | [WiLoR source](https://github.com/rolpotamias/WiLoR), model YAML, `wilor_final.ckpt`, and MANO right/left assets under `mano_data/` |
| LingBot-Map | [LingBot-Map source](https://github.com/Robbyant/lingbot-map); the hand detection scaffold uses its DPT implementation |
| Mask/MANO | Complete initial state plus trained delta for each branch, or matching complete checkpoints. Current validation uses Mask step 300000 and MANO step 180000 |
| Dense matching | Pi3 matching state containing `correspond_decoder` and `correspond_head`; validated internal name `pi32` |
| Retrieval | DINOv2 source containing `hubconf.py`, and the M3 SALAD `dino_salad.ckpt` |

The runtime loads initial states, overlays the branch updates, then loads strictly. It checks that the Mask and MANO frozen modules are identical and that the matching backbone differs only in its register token. The hand token is retained. Checkpoints must come from the corresponding trusted training runs because the original Fast FoundationStereo asset contains a serialized model object.

The example paths describe the required layout. StereoHand Mask/MANO weights are supplied separately; this repository does not assign a public download URL to internal training snapshots. Existing cluster configurations can also supply `hand_config` (YAML) and `backbone_config` (JSON) instead of inline `hand` and `backbones` objects.
