"""One official Pi3 2N decode, separate trained Mask/MANO fusion and heads.

Matching decoder/head are imported from M3. Only the register token differs
between released matching and hand backbones; choose hand token explicitly.
No GT boxes, poses, masks or joints enter inference.
"""

import copy
import json
import sys
import time
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path
import torch
from .calibration import correct_pointmap_gt_k


def checkpoint_state(path):
    from infinihand.training.checkpoint_utils import extract_model_state

    return extract_model_state(torch.load(path, map_location="cpu", mmap=True, weights_only=False))


class SharedHeads:
    def __init__(self, config, device="cuda"):
        started = time.perf_counter()
        self.startup_timings = {}
        if config.get("inference_cache"):
            from .startup_cache import restore

            restore(self, config, device)
            self.configure_tracking_acceleration(config.get("tracking_acceleration", {}))
            self.startup_timings["total_seconds"] = time.perf_counter() - started
            return

        @contextmanager
        def stage(name):
            begin = time.perf_counter()
            try:
                yield
            finally:
                if str(device).startswith("cuda") and torch.cuda.is_initialized():
                    torch.cuda.synchronize(device)
                self.startup_timings[name] = time.perf_counter() - begin

        if config.get("runtime_deps"):
            sys.path.insert(0, config["runtime_deps"])
        from stereohand.model import StereoHand
        from infinihand.models.lingbotmap_hand_v6 import LingBotMapHandConfig
        from .third_party.correspond_head import CorrespondingHead

        if "hand" in config:
            from types import SimpleNamespace

            cfg = SimpleNamespace(**config["hand"])
        else:
            from infinihand.training import engine

            cfg = engine.load_config(config["hand_config"])
        options = (
            dict(config["backbones"])
            if "backbones" in config
            else json.loads(Path(config["backbone_config"]).read_text())
        )
        if options.get("backbone_variant") != "Pi3":
            raise ValueError("This integration requires Pi3, not Pi3X")
        options["frontend_checkpoint"] = ""  # Complete initial+delta state below.
        names = {f.name for f in fields(LingBotMapHandConfig)}
        values = {k: v for k, v in vars(cfg).items() if k in names}
        values["mano_model_path"] = getattr(
            cfg, "mano_model_path", str(Path(cfg.wilor_root) / "mano_data")
        )
        with stage("construct_and_base_weights"):
            mask = StereoHand(LingBotMapHandConfig(**values), options)
        with stage("mask_checkpoints"):
            mask_state = checkpoint_state(config["mask_initial"])
            mask_state.update(checkpoint_state(config["mask_checkpoint"]))
            mask.load_state_dict(mask_state, strict=True)
        print("[shared-heads] Mask checkpoint loaded", flush=True)
        self.pi3, self.stereo = mask.pi3, mask.stereo
        del mask.pi3, mask.stereo
        self.mask = mask
        with stage("mano_module_copy"):
            self.mano = copy.deepcopy(mask)
        with stage("mano_checkpoints_and_audit"):
            mano_state = checkpoint_state(config["mano_initial"])
            mano_state.update(checkpoint_state(config["mano_checkpoint"]))
            for prefix in ("pi3.", "stereo."):
                keys = [k for k in mano_state if k.startswith(prefix)]
                for key in keys:
                    if key not in mask_state or not torch.equal(mano_state[key], mask_state[key]):
                        raise ValueError(f"Mask/MANO frozen modules differ: {key}")
            head_state = {
                k: v for k, v in mano_state.items() if not k.startswith(("pi3.", "stereo."))
            }
            self.mano.load_state_dict(head_state, strict=True)
        print("[shared-heads] MANO checkpoint loaded; frozen modules verified equal", flush=True)
        with stage("matching_checkpoint_and_audit"):
            matching = torch.load(
                config["matching_checkpoint"], map_location="cpu", mmap=True, weights_only=False
            )["model"]
            # Audit every frozen Pi3 parameter, never silently accept other changes.
            differences = []
            for key, tensor in self.pi3.model.state_dict().items():
                if key not in matching or tensor.shape != matching[key].shape:
                    raise ValueError(f"Incompatible matching backbone: {key}")
                if not torch.equal(tensor, matching[key].to(tensor.dtype)):
                    differences.append(key)
            if set(differences) - {"register_token"}:
                raise ValueError(f"Unexpected matching backbone differences: {differences}")
        self.matching_token = matching["register_token"].clone()
        self.provenance = {
            "backbone_differences": differences,
            "token_policy": "hand",
            "mask_step": config.get("mask_step"),
            "mano_step": config.get("mano_step"),
            "shared_pi3_calls_per_window": 1,
            "gt_boxes_used": False,
        }
        with stage("matching_heads_and_transfer"):
            self.correspond_decoder = copy.deepcopy(self.pi3.model.point_decoder)
            self.correspond_head = CorrespondingHead(dim=1024)
            for name in ("correspond_decoder", "correspond_head"):
                module = getattr(self, name)
                module.load_state_dict(
                    {
                        k[len(name) + 1 :]: v
                        for k, v in matching.items()
                        if k.startswith(name + ".")
                    },
                    strict=True,
                )
                module.to(device).eval().requires_grad_(False)
            del mask_state, mano_state, head_state, matching
            for module in (self.pi3, self.stereo, self.mask, self.mano):
                module.to(device).eval().requires_grad_(False)
        # Upstream CameraHead disables autocast internally and casts its input
        # to FP32. FrozenPi3 had converted this previously unused head to BF16.
        self.pi3.model.camera_head.float()
        self.pi3.model.point_head.float()
        self.pi3.model.conf_head.float()
        print(
            "[shared-heads] Ready: one Pi3, one FFS, two independent trained head branches",
            flush=True,
        )
        self.device = device
        self.configure_tracking_acceleration(config.get("tracking_acceleration", {}))
        self.startup_timings["backend"] = "reference"
        self.startup_timings["total_seconds"] = time.perf_counter() - started

    def configure_tracking_acceleration(self, options):
        """Runtime-only settings; changing these starts with an empty cache."""
        from .stereo_feature_cache import StereoFeatureCache
        from .hand_encoder_precision import HandEncoderPrecision

        precision = options.get("hand_encoder_precision", "fp32")
        if precision not in ("fp32", "bf16"):
            raise ValueError("hand_encoder_precision must be fp32 or bf16")
        if hasattr(self, "hand_encoder_precision"):
            self.hand_encoder_precision.close()
        if hasattr(self, "cuda_acceleration"):
            self.cuda_acceleration.close()
            del self.cuda_acceleration
        self.tracking_acceleration = dict(options)
        self.stereo.skip_reverse_geometry = bool(options.get("skip_reverse_geometry", False))
        self.stereo_feature_cache = StereoFeatureCache(options.get("stereo_cache_mib", 0))
        from .image_encoder_cache import ImageEncoderCache

        self.pi3.image_encoder_cache = ImageEncoderCache(options.get("pi3_encoder_cache_mib", 0))
        if any(options.get(k, False) for k in ("cuda_rope", "ffs_cuda_graph")):
            from .cuda_inference import InferenceAcceleration

            self.cuda_acceleration = InferenceAcceleration(self, options)
        self.hand_encoder_precision = HandEncoderPrecision(
            self.mano.hand_feature_provider, precision
        )

    def tracking_acceleration_stats(self):
        return dict(
            options=self.tracking_acceleration,
            stereo=self.stereo_feature_cache.stats(),
            encoder=self.pi3.image_encoder_cache.stats(),
            hand_encoder=self.hand_encoder_precision.stats(),
            cuda=self.cuda_acceleration.stats() if hasattr(self, "cuda_acceleration") else {},
        )

    @torch.no_grad()
    def infer(self, batch, include_mano=True, include_mask=True):
        from stereohand.geometry import sample_pixels
        from infinihand.models.lingbotmap_hand_v6 import LingBotMapHand, LingBotMapBackboneOutput

        if include_mano and not include_mask:
            raise ValueError("MANO requires predicted masks")
        left, right = batch["images"], batch["right_images"]
        left = left.float() / 255 if left.dtype == torch.uint8 else left.float()
        right = right.float() / 255 if right.dtype == torch.uint8 else right.float()
        b, n, c, h, w = left.shape
        if b != 1 or not 2 <= n <= 16 or left.shape != right.shape:
            raise ValueError("Expected B=1, N=2..16 synchronized stereo views")
        if (h, w) != (self.mask.cfg.image_height, self.mask.cfg.image_width):
            raise ValueError("Image size must match trained heads and calibration")
        if h % 14 or w % 14:
            raise ValueError("Pi3 input dimensions must be multiples of 14")
        if hasattr(self, "cuda_acceleration"):
            self.cuda_acceleration.set_image_hw(h, w)
        KL = batch["intrinsics"].reshape(n, 3, 3).float()
        KR = batch["right_intrinsics"].reshape(n, 3, 3).float()
        T = batch["T_right_from_left"].reshape(n, 4, 4).float()
        support = batch.get("right_support")
        support = support.reshape(n, 1, h, w) if support is not None else None
        stereo = self.stereo_feature_cache(self.stereo, left[0], right[0], KL, KR, T, support)
        if hasattr(self.pi3, "image_encoder_cache"):
            self.pi3.image_encoder_cache.keys = getattr(
                self.stereo_feature_cache, "last_keys", None
            )
        print(f"[shared-infer] stereo complete: {n} synchronized pairs", flush=True)
        # Capture shared decode once; the wrapper extracts the four hand taps.
        saved = {}
        decode_calls = 0
        original_decode = self.pi3.model.decode

        def capture(*args, **kwargs):
            nonlocal decode_calls
            decode_calls += 1
            result = original_decode(*args, **kwargs)
            saved["hidden"], saved["pos"] = result
            return result

        self.pi3.model.decode = capture
        try:
            taps = self.pi3(torch.stack((left, right), 2), return_taps=include_mask)
        finally:
            self.pi3.model.decode = original_decode
        if decode_calls != 1:
            raise RuntimeError(f"Expected one joint decode, observed {decode_calls}")
        print(
            f"[shared-infer] Pi3 decode complete: {n * 2} views, calls={decode_calls}", flush=True
        )
        m = self.pi3.model
        with torch.autocast("cuda", dtype=torch.bfloat16):
            corr = self.correspond_decoder(saved["hidden"], xpos=saved["pos"])
            camera = m.camera_decoder(saved["hidden"], xpos=saved["pos"])
            point_features = m.point_decoder(saved["hidden"], xpos=saved["pos"])
            poses = (
                m.camera_head(camera[:, m.patch_start_idx :], h // 14, w // 14)
                .reshape(n, 2, 4, 4)
                .float()
            )
        with torch.autocast("cuda", enabled=False):
            desc, desc_conf = self.correspond_head(corr[:, m.patch_start_idx :].float(), (h, w))
        with torch.autocast("cuda", enabled=False):
            raw_points = m.point_head(
                [point_features[:, m.patch_start_idx :].float()], (h, w)
            ).reshape(n, 2, h, w, 3)
            depth = raw_points[..., 2:].exp()
            local_points = torch.cat((raw_points[..., :2] * depth, depth), -1)
            corrected_points, corrected_valid = correct_pointmap_gt_k(
                local_points, torch.stack((KL, KR), 1)
            )
        desc = desc.reshape(n, 2, h, w, -1)
        masks, mano = {}, {}
        if include_mask:
            xy, conf, aligned_geo = (stereo[k] for k in ("xy", "conf", "aligned_geo"))
            # The alignment is shared by the independently trained fusion branches.
            aligned_taps = (
                [sample_pixels(tap[:, :, 1].flatten(0, 1), xy, (h, w)) for tap in taps]
                if self.tracking_acceleration.get("reuse_tap_alignment", False)
                else None
            )

            def hand_features(model):
                fused = []
                for index, (tap, inject) in enumerate(zip(taps, model.stereo_fusion)):
                    pl, pr = tap[:, :, 0].flatten(0, 1), tap[:, :, 1].flatten(0, 1)
                    aligned = (
                        aligned_taps[index]
                        if aligned_taps is not None
                        else sample_pixels(pr, xy, (h, w))
                    )
                    fused.append(
                        inject(pl, aligned, aligned_geo, conf).reshape(b, n, 2048, h // 14, w // 14)
                    )
                return LingBotMapBackboneOutput(
                    fused[-1], [f.flatten(-2).transpose(-1, -2) for f in fused], 0, None
                )

            common = {
                "intrinsics": batch["intrinsics"],
                "mano_left_basis_b": batch.get("mano_left_basis_b"),
            }
            masks = LingBotMapHand.forward(
                self.mask, left, backbone_output=hand_features(self.mask), heads="mask", **common
            )
            valid_hands = (masks["pred_hand_masks"] > 0.9).any(dim=(-1, -2))
            # Legacy argument names; the supplied boxes are model predictions only.
            mano = (
                LingBotMapHand.forward(
                    self.mano,
                    left,
                    backbone_output=hand_features(self.mano),
                    heads="mano",
                    use_gt_boxes=True,
                    gt_hand_boxes=masks["pred_hand_boxes"],
                    gt_hand_valid=valid_hands,
                    **common,
                )
                if include_mano
                else {}
            )
            if include_mano:
                mano["pred_hand_valid"] = mano["geometry_crop_valid"] & valid_hands
        right_xy, stereo_conf = stereo["right_xy"], stereo["stereo_conf"]
        return {
            "points_gt_k": corrected_points,
            "points_gt_k_valid": corrected_valid,
            "point_correction": "calibrated K pixel rays, preserve predicted axial Z",
            "desc": desc,
            "desc_conf": desc_conf,
            "camera_poses": poses,
            "right_xy": right_xy,
            "stereo_conf": stereo_conf,
            "mask": masks,
            "mano": mano,
            "K": torch.stack((KL, KR), 1),
            "T_rl": T,
            "provenance": dict(self.provenance, observed_decode_calls=decode_calls),
            "image_hw": (h, w),
        }

    @torch.no_grad()
    def verify_hand_equivalence(self, batch, shared_output):
        """Validation only: rerun original stage forwards and compare outputs."""
        common = {
            key: batch[key]
            for key in (
                "right_images",
                "right_intrinsics",
                "T_right_from_left",
                "right_support",
                "intrinsics",
                "mano_left_basis_b",
            )
            if key in batch
        }
        report = {}
        for name, model in (("mask", self.mask), ("mano", self.mano)):
            model.pi3, model.stereo = self.pi3, self.stereo
            kwargs = dict(common, heads=name)
            if name == "mano":
                mask = shared_output["mask"]
                kwargs.update(
                    use_gt_boxes=True,
                    gt_hand_boxes=mask["pred_hand_boxes"],
                    gt_hand_valid=(mask["pred_hand_masks"] > 0.9).any(dim=(-1, -2)),
                )
            try:
                reference = model(batch["images"], **kwargs)
            finally:
                del model.pi3, model.stereo
            differences = {}
            for key, tensor in shared_output[name].items():
                if key.startswith("pred_") and torch.is_tensor(tensor) and key in reference:
                    value = reference[key]
                    if tensor.numel() and tensor.is_floating_point():
                        differences[key] = float((tensor.float() - value.float()).abs().max())
            report[name] = differences
        return report

    @torch.no_grad()
    def verify_matching_token(self, batch, shared_output):
        """Same inputs/search prior; compare original vs shared register token.

        FFS is a pseudo-reference, not GT. Measures stereo local-refinement
        agreement and descriptor change, not temporal matching accuracy.
        """
        from .matching import local_match

        m = self.pi3.model
        left, right = batch["images"], batch["right_images"]
        left = left.float() / 255 if left.dtype == torch.uint8 else left.float()
        right = right.float() / 255 if right.dtype == torch.uint8 else right.float()
        b, n, c, h, w = left.shape
        x = torch.stack((left, right), 2).reshape(b * n * 2, c, h, w).to(self.pi3.dtype)
        x = (x - m.image_mean) / m.image_std
        hand_token = m.register_token.detach().clone()
        try:
            m.register_token.copy_(self.matching_token.to(m.register_token))
            encoded = m.encoder(x, is_training=True)
            if isinstance(encoded, dict):
                encoded = encoded["x_norm_patchtokens"]
            hidden, pos = m.decode(encoded, n * 2, h, w)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = self.correspond_decoder(hidden, xpos=pos)
            reference, _ = self.correspond_head(hidden[:, m.patch_start_idx :].float(), (h, w))
            reference = reference.reshape(n, 2, h, w, -1)
        finally:
            m.register_token.copy_(hand_token)
        cosine = (reference * shared_output["desc"]).sum(-1)
        report = {
            "reference": "FFS stereo correspondence, not GT",
            "search": "same FFS initialization, radius 4, static left samples",
            "descriptor_cosine_mean": float(cosine.mean()),
            "token_restored": True,
        }
        errors = {"hand_token": [], "matching_token": []}
        for i in range(n):
            y, x = torch.meshgrid(
                torch.arange(10, h - 10, max(8, h // 8), device=left.device),
                torch.arange(10, w - 10, max(8, w // 8), device=left.device),
                indexing="ij",
            )
            x, y = x.ravel(), y.ravel()
            static = shared_output["mask"]["pred_hand_masks"][0, i].amax(0) < 0.5
            good = (shared_output["stereo_conf"][i, y, x] > 0.3) & static[y, x]
            uv = torch.stack((x[good], y[good]), -1).float()
            target = shared_output["right_xy"][i, y[good], x[good]]
            for name, features in (
                ("hand_token", shared_output["desc"]),
                ("matching_token", reference),
            ):
                matched, _, _ = local_match(
                    features[i, 0], features[i, 1], uv, target, radius=4, cycle_px=None
                )
                errors[name].append(torch.linalg.vector_norm(matched - target, dim=-1))
        for name, values in errors.items():
            value = torch.cat(values)
            report[name] = {
                "samples": len(value),
                "mean_px": float(value.mean()) if len(value) else None,
                "pck1": float((value < 1).float().mean()) if len(value) else None,
                "pck3": float((value < 3).float().mean()) if len(value) else None,
            }
        return report
