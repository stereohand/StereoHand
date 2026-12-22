"""Current online coverage selector, isolated from BA observation filtering."""

import torch
from .fast_matching import prepare
from .settings import base_keep, gate_key


def coverage_counts(target_index, keep, pixel_count):
    """Exact integer counts without compaction or sorting target pixels."""
    counts = torch.zeros(pixel_count, dtype=torch.int32, device=target_index.device)
    counts.scatter_add_(0, target_index, keep.to(torch.int32))
    # Only these two integers cross to the host; selection remains sequential.
    return torch.stack((keep.sum(), (counts > 0).sum())).tolist()


class OnlineKeyframes:
    def __init__(self, config, threshold):
        from .third_party.projection import compute_idx_i2j_batched

        self.project = compute_idx_i2j_batched
        self.threshold = threshold
        self.masks = {}
        self.denominator = config.get("keyframe_denominator", "valid_static")
        if self.denominator not in ("full_image", "valid_static"):
            raise ValueError("Unknown keyframe_denominator")
        self.coverage_backend = config.get("keyframe_coverage_backend", "torch")
        if self.coverage_backend not in ("torch", "cuda"):
            raise ValueError("Unknown keyframe_coverage_backend")

    @torch.no_grad()
    def decide(
        self,
        ids,
        pred,
        data,
        batch,
        spec,
        nh=1,
        factor_provider=None,
        normalized_desc=None,
        canonical=None,
    ):
        h, w = pred["image_hw"]
        self.masks.setdefault(
            ids[0], torch.zeros(2, h * w, dtype=torch.bool, device=pred["desc"].device)
        )
        desc = prepare(pred["desc"]) if normalized_desc is None else normalized_desc
        pts = pred["points_gt_k"]
        poses = pred["camera_poses"]
        Ks = pred["K"]
        world = (
            torch.einsum("nehwc,neac->nehwa", pts, poses[:, :, :3, :3])
            + poses[:, :, None, None, :3, 3]
        )
        by = (
            {(x["source"], x["target"]): x for x in batch["factors"]}
            if factor_provider is None
            else None
        )
        # Canonical metric geometry is the same per-frame geometry used by factors.
        # Never use pairwise overlap or accepted matches to define these domains.
        eligible = {}
        if self.denominator == "valid_static":
            if canonical is None:
                raise ValueError("valid_static coverage requires canonical geometry")
            for frame in ids:
                point, valid = canonical[frame]
                point = point[0].reshape(-1, 3)
                eligible[frame] = (
                    valid[0].reshape(-1) & torch.isfinite(point).all(-1) & (point[:, 2] > 0.01)
                )
        decisions = []
        refidx = 0
        for j in range(nh, len(ids)):
            dynamic = []
            for eye in (0, 1):
                idx, valid = self.project(
                    world[j, eye].reshape(1, -1, 3), poses[refidx, eye][None], Ks[refidx, eye], h, w
                )
                valid &= pred["points_gt_k_valid"][j, eye].reshape(1, -1)
                if eye:
                    valid &= data["right_support"][0, j, 0].to(desc.device).reshape(1, -1)
                ds = desc[j, eye].reshape(-1, desc.shape[-1])
                dt = desc[refidx, eye].reshape(-1, desc.shape[-1])
                score = (ds * dt[idx[0]]).sum(-1)
                dynamic.append(valid[0] & (score < 0.6))
            self.masks[ids[j]] = torch.stack(dynamic)
            item = (
                by[2 * refidx, 2 * j]
                if factor_provider is None
                else factor_provider(2 * refidx, 2 * j)
            )
            source_excluded = self.masks[ids[refidx]][0]
            target_excluded = self.masks[ids[j]][0]
            if self.denominator == "valid_static":
                source_excluded = source_excluded | ~eligible[ids[refidx]]
                target_excluded = target_excluded | ~eligible[ids[j]]
            if self.coverage_backend == "cuda":
                from .cuda_coverage import counts

                matched = counts(item, source_excluded, target_excluded, w, spec)
            else:
                raw = item["data"]
                uv = raw[:, 3:5].long()
                ti = uv[:, 1] * w + uv[:, 0]
                keep = base_keep(item["flags"], spec) & item["stereo_gates"][gate_key(spec)]
                keep &= ~source_excluded[item["source_index"]] & ~target_excluded[ti]
                occupied = torch.zeros(h * w, dtype=torch.int32, device=ti.device)
                occupied.scatter_add_(0, ti, keep.to(torch.int32))
                # Factor construction emits each source_index once.
                matched = torch.stack((keep.sum(), (occupied > 0).sum()))
            if self.denominator == "valid_static":
                domains = torch.stack(((~source_excluded).sum(), (~target_excluded).sum()))
            else:
                domains = torch.full((2,), h * w, dtype=torch.int64, device=matched.device)
            # A single tiny transfer for sequential control; masks stay on GPU.
            source_count, target_count, source_pixels, target_pixels = torch.cat(
                (matched, domains)
            ).tolist()
            rk = source_count / max(source_pixels, 1)
            rf = target_count / max(target_pixels, 1)
            # Empty support is not evidence of complete coverage. Preserve the
            # previous zero-match behavior and expose it for degeneracy auditing.
            iskey = min(rk, rf) < self.threshold
            decisions.append(
                dict(
                    frame=ids[j],
                    reference=ids[refidx],
                    is_keyframe=iskey,
                    source_fraction=rk,
                    target_fraction=rf,
                    source_count=source_count,
                    target_count=target_count,
                    source_pixels=source_pixels,
                    target_pixels=target_pixels,
                    empty_static_domain=not (source_pixels and target_pixels),
                    denominator=self.denominator,
                    local_index=j,
                    reference_index=refidx,
                )
            )
            if iskey:
                refidx = j
        return decisions
