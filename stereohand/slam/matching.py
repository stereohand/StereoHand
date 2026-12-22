"""Sparse geometry-guided cosine matching following M3's projection/refine path.

Unlike the dense legacy matcher, excludes padded/out-of-frame candidates and
checks bidirectional consistency. Descriptors are compared only within the
same joint Pi3 inference, never across independently decoded windows.
"""

import torch
import torch.nn.functional as F


def sample(desc, uv):
    h, w, _ = desc.shape
    grid = 2 * (uv + 0.5) / uv.new_tensor([w, h]) - 1
    return F.grid_sample(
        desc.permute(2, 0, 1)[None].float(), grid[None, None], align_corners=False
    )[0, :, 0].T


@torch.no_grad()
def local_match(
    source, target, source_uv, predicted_uv, radius=8, min_cosine=0.65, cycle_px=2.0, chunk=256
):
    h, w, _ = target.shape
    offsets = torch.arange(-radius, radius + 1, device=source.device)
    y, x = torch.meshgrid(offsets, offsets, indexing="ij")
    offsets = torch.stack((x.ravel(), y.ravel()), -1)
    query = F.normalize(sample(source, source_uv), dim=-1)
    coords_out, scores = [], []
    for start in range(0, len(query), chunk):
        candidates = predicted_uv[start : start + chunk].round().long()[:, None] + offsets[None]
        valid = (
            (candidates[..., 0] >= 0)
            & (candidates[..., 0] < w)
            & (candidates[..., 1] >= 0)
            & (candidates[..., 1] < h)
        )
        safe = candidates.clone()
        safe[..., 0].clamp_(0, w - 1)
        safe[..., 1].clamp_(0, h - 1)
        features = F.normalize(target[safe[..., 1], safe[..., 0]].float(), dim=-1)
        similarity = (
            (features * query[start : start + chunk, None]).sum(-1).masked_fill(~valid, -torch.inf)
        )
        best_score, best = similarity.max(-1)
        coords_out.append(candidates[torch.arange(len(best), device=best.device), best].float())
        scores.append(best_score)
    if not coords_out:
        return (
            source_uv.clone(),
            source_uv.new_empty(0),
            torch.zeros(0, dtype=torch.bool, device=source.device),
        )
    uv, score = torch.cat(coords_out), torch.cat(scores)
    ok = torch.isfinite(predicted_uv).all(-1) & torch.isfinite(score) & (score >= min_cosine)
    if cycle_px is not None:
        reverse, _, reverse_ok = local_match(
            target,
            source,
            uv,
            source_uv,
            radius=radius,
            min_cosine=min_cosine,
            cycle_px=None,
            chunk=chunk,
        )
        ok &= reverse_ok & (torch.linalg.vector_norm(reverse - source_uv, dim=-1) <= cycle_px)
    return uv, score, ok
