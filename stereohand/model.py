import os
import json
import sys
from pathlib import Path
import torch
from torch import nn
from infinihand.models.lingbotmap_hand_v6 import LingBotMapHand, LingBotMapBackboneOutput
from .backbones import FrozenPi3, FrozenStereo
from .geometry import rectify, correspondence, sample_pixels
from .fusion import StereoInjection


class HeadScaffold(nn.Module):
    """Instantiate the unchanged DPT head without instantiating a LingBot backbone."""

    def __init__(self, cfg):
        super().__init__()
        sys.path.insert(0, cfg.lingbotmap_root)
        from lingbot_map.heads.dpt_head import DPTHead

        self.model = nn.Module()
        self.model.depth_head = DPTHead(dim_in=2048, intermediate_layer_idx=[0, 1, 2, 3])
        self.model.camera_head = None
        self.lingbot_gradient_checkpoint_effective_blocks = 0
        self.last_step_memory_stats = {}

    def forward(self, *args, **kwargs):
        raise RuntimeError("StereoHand must supply fused backbone_output")


class StereoHand(LingBotMapHand):
    def __init__(self, cfg, stereo_config=None):
        from .compat import legacy_mano_assets

        legacy_mano_assets()
        options = stereo_config or json.loads(Path(os.environ["STEREOHAND_CONFIG"]).read_text())
        if cfg.hand_feature_provider != "wilor":
            raise ValueError("Initial StereoHand preserves WiLoR hand crop provider")
        cfg.lingbot_enable_camera_head = False
        cfg.step_memory_enabled = False
        super().__init__(cfg, backbone=HeadScaffold(cfg))
        self.pi3 = FrozenPi3(
            options["pi3_repo"],
            options["pi3_checkpoint"],
            variant=options.get("backbone_variant", "Pi3"),
        )
        self.stereo = FrozenStereo(
            options["stereo_repo"], options["stereo_checkpoint"], options.get("stereo_iters", 8)
        )
        self.stereo_fusion = nn.ModuleList(
            [
                StereoInjection(
                    stereo_channels=self.stereo.feature_channels,
                    width=options.get("fusion_width", 256),
                )
                for _ in range(4)
            ]
        )
        self.stereo_config = options
        self.initialization_report = {}
        if options.get("frontend_checkpoint"):
            from infinihand.training.checkpoint_utils import (
                extract_model_state,
                load_checkpoint_payload,
            )

            state = extract_model_state(load_checkpoint_payload(options["frontend_checkpoint"]))
            own = self.state_dict()
            selected = {
                k: v
                for k, v in state.items()
                if k in own and not k.startswith(("pi3.", "stereo.", "stereo_fusion.", "backbone."))
            }
            if not selected or "_mano_translation_convention" not in selected:
                raise ValueError("Missing compatible wrist-convention frontend weights")
            incompatible = super().load_state_dict(selected, strict=False)
            self.initialization_report = {
                "loaded_keys": len(selected),
                "frontend_missing": [
                    k
                    for k in incompatible.missing_keys
                    if not k.startswith(("pi3.", "stereo.", "stereo_fusion.", "backbone."))
                ],
            }
            print("[StereoHand frontend init]", self.initialization_report, flush=True)
        if options.get("temporal_initial_checkpoint"):
            from infinihand.training.checkpoint_utils import (
                extract_model_state,
                load_checkpoint_payload,
            )

            for path in (
                options.get("temporal_initial_model"),
                options["temporal_initial_checkpoint"],
            ):
                if path:
                    state = extract_model_state(load_checkpoint_payload(path))
                    unexpected = self.load_state_dict(state, strict=False).unexpected_keys
                    if unexpected:
                        raise ValueError(
                            "Unexpected temporal initialization keys: " + str(unexpected)
                        )

    def forward(
        self,
        images,
        *,
        right_images,
        right_intrinsics,
        T_right_from_left,
        right_support=None,
        **kwargs,
    ):
        if kwargs.get("heads") == "camera":
            raise ValueError("Camera-head training is not implemented in StereoHand")
        left = images.float() / 255 if images.dtype == torch.uint8 else images.float()
        right = (
            right_images.float() / 255
            if right_images.dtype == torch.uint8
            else right_images.float()
        )
        if left.shape != right.shape or left.ndim != 5:
            raise ValueError("Expected synchronized [B,N,3,H,W] images")
        b, n, c, h, w = left.shape
        if (h, w) != (self.cfg.image_height, self.cfg.image_width):
            raise ValueError("No implicit resize: images and calibration must agree")
        KL = kwargs["intrinsics"].reshape(b * n, 3, 3).float()
        KR = right_intrinsics.reshape(b * n, 3, 3).float()
        T = T_right_from_left.reshape(b * n, 4, 4).float()
        support = right_support.reshape(b * n, 1, h, w) if right_support is not None else None
        with torch.no_grad():
            lrect, rrect, HL, HR, vl, vr = rectify(
                left.flatten(0, 1), right.flatten(0, 1), KL, KR, T, right_support=support
            )
            disp, geo, confidence = self.stereo(lrect, rrect, vl, vr)
            taps = self.pi3(torch.stack((left, right), 2))
            xy, rect, valid = correspondence(disp, HL, HR, (h // 14, w // 14), (h, w))
            conf = sample_pixels(confidence, rect, (h, w)) * valid.float()
            aligned_geo = sample_pixels(geo, rect, (h, w))
        fused = []
        for tap, inject in zip(taps, self.stereo_fusion):
            pl = tap[:, :, 0].flatten(0, 1)
            pr = tap[:, :, 1].flatten(0, 1)
            aligned = sample_pixels(pr, xy, (h, w))
            fused.append(
                inject(pl, aligned, aligned_geo, conf).reshape(b, n, 2048, h // 14, w // 14)
            )
        tokens = [f.flatten(-2).transpose(-1, -2) for f in fused]
        features = LingBotMapBackboneOutput(fused[-1], tokens, 0, None)
        result = super().forward(left, backbone_output=features, **kwargs)
        result["stereo_reliable_fraction"] = conf.detach().mean()
        return result
