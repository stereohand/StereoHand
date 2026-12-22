"""Shared pixel grid and background mask construction."""

import torch


def pixel_grid(h, w, device):
    y, x = torch.meshgrid(
        torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
    )
    return torch.stack((x, y), -1).reshape(-1, 2).float()


@torch.no_grad()
def background_masks(pred):
    n, _, h, w, _ = pred["points_gt_k"].shape
    mask = pred["mask"]["pred_hand_masks"][0].amax(1)
    mask = torch.nn.functional.max_pool2d((mask > 0.5).float()[:, None], 9, 1, 4)[:, 0] > 0.5
    right = torch.zeros_like(mask)
    for i in range(n):
        uv = pred["right_xy"][i]
        ok = (
            mask[i]
            & torch.isfinite(uv).all(-1)
            & (uv[..., 0] >= 0)
            & (uv[..., 0] < w)
            & (uv[..., 1] >= 0)
            & (uv[..., 1] < h)
        )
        u = uv[ok].round().long()
        right[i, u[:, 1].clamp(0, h - 1), u[:, 0].clamp(0, w - 1)] = True
    right = torch.nn.functional.max_pool2d(right.float()[:, None], 9, 1, 4)[:, 0] > 0.5
    return ~torch.stack((mask, right), 1)
