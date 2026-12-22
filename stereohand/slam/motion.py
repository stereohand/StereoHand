"""Stereo correspondence consistency used by the frozen local BA baseline."""

import torch
from .matching import sample


def source_index(f, K, h, w):
    p = f.data[:, :3] @ K[f.source].T
    uv = (p[:, :2] / p[:, 2:].clamp_min(1e-6)).round().long()
    return uv[:, 1].clamp(0, h - 1) * w + uv[:, 0].clamp(0, w - 1)


def flow_map(f, K, h, w):
    ix = source_index(f, K, h, w)
    flow = torch.full((h * w, 2), float("nan"), device=K.device)
    flow[ix] = f.data[:, 3:5]
    return flow.reshape(h, w, 2)


def stereo_gate(left, right, K, right_xy_i, right_xy_j, h, w, threshold=3.0):
    """Restore target temporal-vs-FFS <3px check, without FFS confidence veto."""
    if not len(left.data) or not len(right.data):
        return (
            torch.zeros(len(left.data), device=K.device, dtype=torch.bool),
            torch.zeros(len(right.data), device=K.device, dtype=torch.bool),
            torch.full((len(left.data),), float("inf"), device=K.device),
        )
    li = source_index(left, K, h, w)
    ru = right_xy_i.reshape(-1, 2)[li]
    rf = flow_map(right, K, h, w)
    actual = sample(rf, ru)
    expected = sample(right_xy_j, left.data[:, 3:5])
    error = torch.linalg.vector_norm(actual - expected, dim=-1)
    lkeep = torch.isfinite(error) & (error < threshold)
    # Only right-source pixels supported by an accepted left stereo cycle.
    rx = ru.round().long()
    inside = (
        torch.isfinite(ru).all(-1)
        & (rx[:, 0] >= 0)
        & (rx[:, 0] < w)
        & (rx[:, 1] >= 0)
        & (rx[:, 1] < h)
    )
    accepted_right = torch.zeros(h * w, device=K.device, dtype=torch.bool)
    selected = lkeep & inside
    accepted_right[rx[selected, 1] * w + rx[selected, 0]] = True
    rkeep = accepted_right[source_index(right, K, h, w)]
    return lkeep, rkeep, error
