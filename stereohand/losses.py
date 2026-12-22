"""Hand losses with GT-gated temporal targets on synchronized stereo clips."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from infinihand.training.losses import LingBotMapHandLoss, axis_angle_to_matrix

TERMS = (
    "beta",
    "wrist_velocity",
    "wrist_acceleration",
    "joint_velocity",
    "rotation",
    "excess_acceleration",
    "mask_warp",
)


def robust(x):
    return F.smooth_l1_loss(x, torch.zeros_like(x), beta=1.0, reduction="none")


def mean_valid(x, valid):
    while valid.ndim < x.ndim:
        valid = valid.unsqueeze(-1)
    valid = valid.expand_as(x)
    return torch.where(valid, x, torch.zeros_like(x)).sum() / valid.sum().clamp_min(1)


def temporal_terms(output, target, cfg):
    """Single-sample call, preserving the trainer's equal sample weighting."""
    ref = next(v for v in output.values() if torch.is_tensor(v) and v.is_floating_point())
    zero = ref.reshape(-1)[:0].sum()
    losses = {k: zero for k in TERMS}
    counts = {}
    times = target["timestamps_seconds"].double()
    time_ok = target["timestamps_valid"].bool() & torch.isfinite(times)
    dt = times[:, 1:] - times[:, :-1]
    pairs = time_ok[:, 1:] & time_ok[:, :-1] & (dt > 1e-5) & (dt <= cfg.get("max_gap_seconds", 0.5))
    dt = torch.where(pairs, dt, torch.ones_like(dt)).float()
    hand_valid = target["hand_valid"].bool()
    if "pred_keypoints_3d_camera" in output and "keypoints_3d" in target:
        if output.get("camera_output_space") != "image_camera":
            raise ValueError("Temporal MANO requires image-camera coordinates")
        if (
            "mano_selected_valid" in output
            and (hand_valid & ~output["mano_selected_valid"].bool()).any()
        ):
            raise ValueError("Disable per-frame random MANO selection for temporal training")
        pred, gt = output["pred_keypoints_3d_camera"].float(), target["keypoints_3d"].float()
        valid = hand_valid & target["mano_valid"].bool() & target["keypoints_3d_valid"].bool()
        valid = valid & torch.isfinite(gt).all(dim=(-1, -2))
        # Invalid labels never enter subtraction/matmul, including NaN placeholders.
        pred = torch.where(valid[..., None, None], pred, torch.zeros_like(pred))
        gt = torch.where(valid[..., None, None], gt, torch.zeros_like(gt))
        beta = output["pred_mano_params"]["betas"].float()
        bv = hand_valid & target["mano_valid"].bool() & time_ok[..., None]
        safe_beta = torch.where(bv[..., None], beta, torch.zeros_like(beta))
        center = (safe_beta.sum(1) / bv.sum(1).clamp_min(1)[..., None]).detach()
        losses["beta"] = mean_valid(
            robust((safe_beta - center[:, None]) / cfg.get("beta_scale", 1.0)), bv
        )
        counts["beta_frames"] = bv.sum()
        # Use one GT C2W transform for prediction AND label. No predicted pose gradients.
        world_ok = torch.zeros(pred.shape[0], dtype=torch.bool, device=pred.device)
        if "camera_poses" in target:
            C = target["camera_poses"].detach().float()
            cv = target["camera_trajectory_valid"].bool() & torch.isfinite(C).all(dim=(-1, -2))
            world_ok = cv.all(1)
            C = torch.where(cv[..., None, None], C, torch.eye(4, device=C.device))
            pw = (
                torch.einsum("btij,bthkj->bthki", C[..., :3, :3], pred) + C[:, :, None, None, :3, 3]
            )
            gw = torch.einsum("btij,bthkj->bthki", C[..., :3, :3], gt) + C[:, :, None, None, :3, 3]
            pred = torch.where(world_ok[:, None, None, None, None], pw, pred)
            gt = torch.where(world_ok[:, None, None, None, None], gw, gt)
        pv = valid[:, 1:] & valid[:, :-1] & pairs[..., None]
        tv = pv[:, 1:] & pv[:, :-1]

        def velocity(x):
            return (x[:, 1:] - x[:, :-1]) / dt[..., None, None, None]

        vp, vg = velocity(pred), velocity(gt)
        ap = 2 * (vp[:, 1:] - vp[:, :-1]) / (dt[:, 1:] + dt[:, :-1])[..., None, None, None]
        ag = 2 * (vg[:, 1:] - vg[:, :-1]) / (dt[:, 1:] + dt[:, :-1])[..., None, None, None]
        losses["wrist_velocity"] = mean_valid(
            robust((vp[..., 0, :] - vg[..., 0, :]) / cfg.get("velocity_scale", 0.1)), pv
        )
        losses["wrist_acceleration"] = mean_valid(
            robust((ap[..., 0, :] - ag[..., 0, :]) / cfg.get("acceleration_scale", 1.0)), tv
        )
        rp, rg = pred - pred[..., :1, :], gt - gt[..., :1, :]
        losses["joint_velocity"] = mean_valid(
            robust(
                (velocity(rp)[..., 1:, :] - velocity(rg)[..., 1:, :])
                / cfg.get("velocity_scale", 0.1)
            ),
            pv,
        )
        extra = (
            ap[..., 0, :].norm(dim=-1)
            - ag[..., 0, :].norm(dim=-1)
            - cfg.get("acceleration_margin", 0.5)
        ).clamp_min(0)
        losses["excess_acceleration"] = mean_valid(
            robust(extra / cfg.get("acceleration_scale", 1.0)), tv & world_ok[:, None, None]
        )
        # atan2-based SO(3) angle has zero residual at identity (unlike clipped acos).
        R = output["pred_mano_params"]["hand_pose"].float()
        labels = target["mano_params"][..., 3:48].float().reshape(*valid.shape, 15, 3)
        labels = torch.where(valid[..., None, None], labels, torch.zeros_like(labels))
        G = axis_angle_to_matrix(labels)
        R = torch.where(valid[..., None, None, None], R, torch.eye(3, device=R.device))
        dR, dG = R[:, :-1].transpose(-1, -2) @ R[:, 1:], G[:, :-1].transpose(-1, -2) @ G[:, 1:]
        E = dR.transpose(-1, -2) @ dG
        skew = (
            torch.stack(
                (
                    E[..., 2, 1] - E[..., 1, 2],
                    E[..., 0, 2] - E[..., 2, 0],
                    E[..., 1, 0] - E[..., 0, 1],
                ),
                -1,
            )
            * 0.5
        )
        angle = torch.atan2(skew.norm(dim=-1), (E.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * 0.5)
        losses["rotation"] = mean_valid(
            robust(angle / dt[..., None, None] / cfg.get("angular_velocity_scale", 1.0)), pv
        )
        counts.update(mano_pairs=pv.sum(), mano_triples=tv.sum(), world_clips=world_ok.sum())
    if "pred_hand_masks" in output and "temporal_grids" in target:
        grids, visibility = (
            target["temporal_grids"].detach(),
            target["temporal_visibility"].detach().bool(),
        )
        # Grid convention: [B,T-1,direction,hand,H,W,xy], target -> source.
        H, W = grids.shape[-3:-1]
        p = output["pred_hand_masks"].float()
        p = F.interpolate(
            p.flatten(0, 2)[:, None], (H, W), mode="bilinear", align_corners=False
        ).reshape(*p.shape[:3], H, W)
        total = zero
        count = 0
        for direction in range(2):
            source, destination = (p[:, :-1], p[:, 1:]) if direction == 0 else (p[:, 1:], p[:, :-1])
            grid = grids[:, :, direction].float().flatten(0, 2)
            warped = F.grid_sample(
                source.detach().flatten(0, 2)[:, None],
                grid,
                align_corners=False,
                padding_mode="zeros",
            )[:, 0].reshape_as(destination)
            valid = visibility[:, :, direction] & pairs[..., None, None, None]
            residual = robust((destination - warped) / cfg.get("mask_scale", 0.1))
            total = total + torch.where(valid, residual, torch.zeros_like(residual)).sum()
            count = count + valid.sum()
        losses["mask_warp"] = total / count.clamp_min(1)
        counts["mask_pixels"] = count
    return losses, counts


class TemporalHandLoss(LingBotMapHandLoss):
    def __init__(self, *args, temporal_config, **kwargs):
        super().__init__(*args, **kwargs)
        self.temporal_config = temporal_config
        self.temporal_step = 0
        self.last_temporal_graph = {}
        if self.weights.velocity_smooth_weight or self.weights.betas_consistency_weight:
            raise ValueError("Disable legacy temporal weights to avoid double counting")

    def _forward_single(self, output, target):
        base_target = (
            target
            if self.camera_hand_loss_enabled
            else {
                k: v
                for k, v in target.items()
                if k
                not in (
                    "mano_params",
                    "mano_valid",
                    "keypoints_3d",
                    "keypoints_3d_valid",
                    "keypoints_3d_joint_valid",
                    "keypoints_2d_image",
                )
            }
        )
        losses = super()._forward_single(output, base_target)
        terms, counts = temporal_terms(output, target, self.temporal_config)
        stage = "mano" if self.camera_hand_loss_enabled else "mask"
        weights = self.temporal_config["weights"][stage]
        warmup = self.temporal_config.get("warmup_steps", 1000)
        ramp = min(1.0, max(0.0, self.temporal_step / max(warmup, 1))) if warmup else 1.0
        self.last_temporal_graph = terms
        addition = losses["objective"] * 0.0
        for name, value in terms.items():
            weight = weights.get(name, 0.0)
            weighted = value * weight * ramp if weight else value.new_zeros(())
            addition = addition + weighted
            losses["temporal_" + name] = value.detach()
            losses["temporal_" + name + "_weighted"] = weighted.detach()
        for name, value in counts.items():
            losses["temporal_count_" + name] = torch.as_tensor(
                value, device=addition.device
            ).float()
        losses["objective"] = losses["objective"] + addition
        losses["objective_per_sample"] = losses["objective"].reshape(1)
        losses["temporal_total_weighted"] = addition.detach()
        for name in ("loss_grouped_objective", "weighted/grouped_objective"):
            if name in losses:
                losses[name] = losses[name] + addition.detach()
        losses["temporal_ramp"] = addition.new_tensor(ramp)
        return losses


def install_temporal(engine, options):
    """Attach temporal targets and losses to the shared training engine."""
    from .temporal_warp import make_warps

    config = options.get("temporal_loss")
    if not config or not config.get("enabled", False):
        return
    if config.get("weights_file"):
        config = dict(
            config, weights=json.loads(Path(config["weights_file"]).read_text())["weights"]
        )
    original_target = engine.build_training_target
    original_loader = engine.load_config

    def load_config(path):
        cfg = original_loader(path)
        if cfg.mano_random_valid_hand:
            raise ValueError("Temporal training requires mano_random_valid_hand=false")
        return cfg

    def build_target(batch, cfg):
        target, other = original_target(batch, cfg)
        for key in ("camera_poses", "camera_trajectory_valid"):
            if key in batch:
                target[key] = batch[key]
        if "timestamps_seconds" not in target or "timestamps_valid" not in target:
            raise ValueError(
                "Temporal training requires recorded timestamps; no implicit FPS fallback"
            )
        if config["weights"]["mask"].get("mask_warp", 0) and "hand_masks" in target:
            target["temporal_grids"], target["temporal_visibility"] = make_warps(
                target, batch["mano_left_basis_b"], config
            )
        return target, other

    engine.load_config = load_config
    engine.build_training_target = build_target
    engine.LingBotMapHandLoss = lambda *args, **kwargs: TemporalHandLoss(
        *args, temporal_config=config, **kwargs
    )
