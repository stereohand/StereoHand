"""GT K point-cloud correction in per-view camera coordinates.

K must describe the same undistorted, resized image as the pointmap.
This preserves axial Z; it does not recover metric depth or correct poses.
"""

import torch


def correct_pointmap_gt_k(points, K_gt, K_pred=None):
    """[..., H,W,3] points; [...,3,3] K. Return points and valid mask.

    Default: exact pointmap pixel rays. With K_pred: preserve the projection
    under K_pred using inv(K_gt) @ K_pred, including pointmap fit residuals.
    Invalid points are zeroed and must be excluded using the returned mask.
    """
    points, K_gt = points.float(), K_gt.float()
    h, w = points.shape[-3:-1]
    if points.shape[-1] != 3 or K_gt.shape[-2:] != (3, 3):
        raise ValueError("Expected pointmap and 3x3 K")
    if not torch.isfinite(K_gt).all() or (torch.linalg.det(K_gt).abs() < 1e-9).any():
        raise ValueError("Invalid GT K")
    if K_pred is None:
        y, x = torch.meshgrid(
            torch.arange(h, device=points.device),
            torch.arange(w, device=points.device),
            indexing="ij",
        )
        uv = torch.stack((x, y, torch.ones_like(x)), -1).float()
        rays = torch.einsum("...ij,hwj->...hwi", torch.linalg.inv(K_gt), uv)
        corrected = rays / rays[..., 2:].clamp_min(1e-12) * points[..., 2:]
    else:
        transform = torch.linalg.solve(K_gt, K_pred.float())
        corrected = torch.einsum("...ij,...hwj->...hwi", transform, points)
    valid = (
        torch.isfinite(points).all(-1) & torch.isfinite(corrected).all(-1) & (points[..., 2] > 0)
    )
    return torch.where(valid[..., None], corrected, torch.zeros_like(corrected)), valid
