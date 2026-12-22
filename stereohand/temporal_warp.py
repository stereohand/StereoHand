"""Detached GT-MANO surface correspondence with two-hand z-buffer visibility."""

from functools import lru_cache
import numpy as np
import torch
import torch.nn.functional as F
from .refinement.mano import load_mano
from infinihand.training.losses import axis_angle_to_matrix


@lru_cache(maxsize=4)
def decoder(path, root, side, basis):
    return load_mano(path, side, root, basis)


def raster(vertices, faces, K, height, width):
    """CPU reference rasterizer; perspective-correct barycentrics, pixel centres."""
    depth = np.full((height, width), np.inf, np.float32)
    face_ids = np.full((height, width), -1, np.int32)
    bary = np.zeros((height, width, 3), np.float32)
    uvz = vertices @ K.T
    uv = uvz[:, :2] / np.maximum(uvz[:, 2:], 1e-8)
    for i, face in enumerate(faces):
        z = vertices[face, 2]
        if (z <= 1e-4).any():
            continue
        tri = uv[face]
        lo = np.maximum(np.floor(tri.min(0)).astype(int), 0)
        hi = np.minimum(np.ceil(tri.max(0)).astype(int), [width - 1, height - 1])
        if (hi < lo).any():
            continue
        a, b, c = tri
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-8:
            continue
        yy, xx = np.mgrid[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
        x = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / den
        y = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / den
        screen = np.stack([x, y, 1 - x - y], -1)
        weights = screen / z
        zd = 1 / np.maximum(weights.sum(-1), 1e-8)
        sl = np.s_[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
        good = (screen.min(-1) >= -1e-6) & (zd < depth[sl])
        depth[sl][good] = zd[good]
        face_ids[sl][good] = i
        bary[sl][good] = (weights * zd[..., None])[good]
    return depth, face_ids, bary


def make_warps(target, basis_b, config):
    """Only labeled visible hand interiors are coupled. No prediction gates."""
    params = target["mano_params"].detach().cpu().double()
    gt_j = target["keypoints_3d"].detach().cpu().double()
    valid = (target["mano_valid"] & target["hand_valid"]).detach().cpu().numpy()
    masks = target["hand_masks"].detach().float().cpu()
    B, T, _, full_h, full_w = masks.shape
    scale = config.get("warp_downsample", 4)
    H, W = max(2, full_h // scale), max(2, full_w // scale)
    masks = (
        F.interpolate(masks.flatten(0, 2)[:, None], (H, W), mode="nearest")
        .reshape(B, T, 2, H, W)
        .numpy()
        > 0.5
    )
    # Erode one low-resolution pixel; avoid mask boundaries and uncertain occlusion edges.
    import cv2

    for b in range(B):
        for t in range(T):
            for h in range(2):
                masks[b, t, h] = (
                    cv2.erode(masks[b, t, h].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                )
    K = target["intrinsics"].detach().cpu().numpy().copy()
    K[..., 0, :] *= W / full_w
    K[..., 1, :] *= H / full_h
    K[..., 0, 2] += 0.5 * W / full_w - 0.5
    K[..., 1, 2] += 0.5 * H / full_h - 0.5
    grids = np.zeros((B, T - 1, 2, 2, H, W, 2), np.float32)
    visibility = np.zeros((B, T - 1, 2, 2, H, W), bool)
    valid &= target["hand_mask_valid"].detach().cpu().numpy()
    for b in range(B):
        verts = []
        faces = []
        for h in range(2):
            bases = basis_b[b].detach().cpu().bool().numpy()
            if not (bases == bases[0]).all():
                raise ValueError("MANO basis must be consistent within a clip")
            model = decoder(
                config["mano_model_path"], config["wilor_root"], h, "B" if bases[0] else "A"
            )
            p = torch.where(
                torch.tensor(valid[b, :, h])[:, None],
                params[b, :, h],
                torch.zeros_like(params[b, :, h]),
            )
            with torch.no_grad():
                rotations = axis_angle_to_matrix(p[:, :48].reshape(T, 16, 3))
                out = model(
                    global_orient=rotations[:, :1],
                    hand_pose=rotations[:, 1:],
                    betas=p[:, 48:58],
                    pose2rot=False,
                )
            # Exclude inconsistent mesh/joint conventions instead of warping with a wrong hand.
            expected = gt_j[b, :, h] - gt_j[b, :, h, :1]
            reconstructed = out.joints - out.joints[:, :1]
            geometry_error = (reconstructed - expected).norm(dim=-1).mean(-1).numpy()
            valid[b, :, h] &= np.isfinite(geometry_error) & (
                geometry_error < config.get("warp_geometry_tolerance", 0.005)
            )
            v = (out.vertices - out.joints[:, :1] + gt_j[b, :, h, :1]).numpy()
            v[~valid[b, :, h]] = 0
            verts.append(v)
            faces.append(np.asarray(model.faces, np.int32) + 778 * h)
        vertices = np.concatenate(verts, 1)
        topology = np.concatenate(faces)
        renders = [raster(vertices[t], topology, K[b, t], H, W) for t in range(T)]
        for t in range(T - 1):
            for direction, (src, dst) in enumerate(((t, t + 1), (t + 1, t))):
                zd, fi, bc = renders[dst]
                pix = fi >= 0
                yy, xx = np.where(pix)
                if not len(xx):
                    continue
                ids = fi[yy, xx]
                hand = (ids >= len(faces[0])).astype(int)
                points = (vertices[src][topology[ids]] * bc[yy, xx, :, None]).sum(1)
                uvz = points @ K[b, src].T
                uv = uvz[:, :2] / np.maximum(uvz[:, 2:], 1e-8)
                sx = np.rint(uv[:, 0]).astype(int)
                sy = np.rint(uv[:, 1]).astype(int)
                inbounds = (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H) & (points[:, 2] > 1e-4)
                sx = np.clip(sx, 0, W - 1)
                sy = np.clip(sy, 0, H - 1)
                zs, fs, _ = renders[src]
                ok = (
                    inbounds
                    & (fs[sy, sx] >= 0)
                    & (np.abs(zs[sy, sx] - points[:, 2]) < config.get("warp_depth_tolerance", 0.01))
                )
                ok &= (fs[sy, sx] >= len(faces[0])).astype(int) == hand
                ok &= (
                    valid[b, src, hand]
                    & valid[b, dst, hand]
                    & masks[b, src, hand, sy, sx]
                    & masks[b, dst, hand, yy, xx]
                )
                for h in range(2):
                    use = ok & (hand == h)
                    y, x = yy[use], xx[use]
                    grids[b, t, direction, h, y, x] = (uv[use] + 0.5) / np.array([W, H]) * 2 - 1
                    visibility[b, t, direction, h, y, x] = True
    device = target["intrinsics"].device
    return torch.from_numpy(grids).to(device), torch.from_numpy(visibility).to(device)
