"""All homographies map pixel centers; all poses use OpenCV meters."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def pixel_grid(h, w, device, dtype=torch.float32):
    y, x = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack((x, y), -1)


def transform_pixels(H, xy):
    p = torch.cat((xy, torch.ones_like(xy[..., :1])), -1)
    q = torch.einsum("bij,bhwj->bhwi", H, p)
    valid = torch.isfinite(q).all(-1) & (q[..., 2] > 1e-8)
    return q[..., :2] / q[..., 2:].clamp_min(1e-8), valid


def sample_pixels(tensor, xy, image_hw):
    h, w = image_hw
    grid = 2 * (xy + 0.5) / xy.new_tensor([w, h]) - 1
    return F.grid_sample(tensor.float(), grid, align_corners=False, padding_mode="zeros")


def rectify(left, right, KL, KR, Trl, left_support=None, right_support=None):
    """Rectify frozen stereo inputs only; keep Pi3/head images and labels unchanged."""
    b, _, h, w = left.shape
    hs = []
    hrs = []
    for a, k, t in zip(
        KL.detach().cpu().numpy(), KR.detach().cpu().numpy(), Trl.detach().cpu().numpy()
    ):
        a, k, t = (np.asarray(x, dtype=np.float64) for x in (a, k, t))
        r1, r2, p1, p2, *_ = cv2.stereoRectify(
            a,
            np.zeros(5),
            k,
            np.zeros(5),
            (w, h),
            t[:3, :3],
            t[:3, 3],
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0,
        )
        if not (p2[0, 3] < 0 and abs(p2[1, 3]) < 1e-5):
            raise ValueError("Expected ordered horizontal L/R pair after rectification")
        hs.append(p1[:3, :3] @ r1 @ np.linalg.inv(a))
        hrs.append(p2[:3, :3] @ r2 @ np.linalg.inv(k))
    HL = torch.as_tensor(np.array(hs), device=left.device, dtype=torch.float32)
    HR = torch.as_tensor(np.array(hrs), device=left.device, dtype=torch.float32)
    xy = pixel_grid(h, w, left.device)[None].expand(b, -1, -1, -1)
    outputs = []
    supports = []
    for im, H, support in [(left, HL, left_support), (right, HR, right_support)]:
        src, ok = transform_pixels(torch.linalg.inv(H), xy)
        bounds = (
            ok
            & (src[..., 0] >= 0)
            & (src[..., 0] <= w - 1)
            & (src[..., 1] >= 0)
            & (src[..., 1] <= h - 1)
        )
        if support is None:
            support = im.new_ones((b, 1, h, w))
        valid = bounds[:, None] & (sample_pixels(support.float(), src, (h, w)) > 0.999)
        outputs.append(sample_pixels(im, src, (h, w)))
        supports.append(valid)
    return *outputs, HL, HR, *supports


def correspondence(disparity, HL, HR, grid_hw, image_hw):
    """Original left feature centers -> rectified disparity -> original right pixels."""
    gh, gw = grid_hw
    h, w = image_hw
    b = disparity.shape[0]
    xy = pixel_grid(gh, gw, disparity.device)
    xy = (xy + 0.5) * xy.new_tensor([w / gw, h / gh]) - 0.5
    xy = xy[None].expand(b, -1, -1, -1)
    rect, valid = transform_pixels(HL, xy)
    d = sample_pixels(disparity, rect, (h, w))[:, 0]
    rp = rect.clone()
    rp[..., 0] -= d
    right, v = transform_pixels(torch.linalg.inv(HR), rp)
    for pts in (rect, rp, right):
        valid &= (
            (pts[..., 0] >= 0)
            & (pts[..., 0] <= w - 1)
            & (pts[..., 1] >= 0)
            & (pts[..., 1] <= h - 1)
        )
    valid &= v & torch.isfinite(d) & (d > 0)
    return (
        right.nan_to_num(nan=-1e6, posinf=-1e6, neginf=-1e6),
        rect.nan_to_num(nan=-1e6, posinf=-1e6, neginf=-1e6),
        valid[:, None],
    )
