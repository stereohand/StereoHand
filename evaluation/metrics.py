"""Paper metrics for synchronized left-camera observations and metric rig poses."""

import numpy as np


def align(source, target, *, scale=False):
    """Least-squares proper rotation and translation, optionally with a uniform scale."""
    x, y = source.reshape(-1, 3), target.reshape(-1, 3)
    x0, y0 = x.mean(0), y.mean(0)
    u, singular, vt = np.linalg.svd((x - x0).T @ (y - y0))
    sign = np.ones(3)
    sign[-1] = np.linalg.det(vt.T @ u.T)
    matrix = (vt.T * sign) @ u.T
    if scale:
        variance = np.square(x - x0).sum()
        if variance <= 0:
            raise ValueError("Degenerate similarity fit")
        matrix *= (sign @ singular) / variance
    return matrix, y0 - matrix @ x0


def tracking(pred, gt, valid, time):
    valid = valid & np.isfinite(gt).all((1, 2))
    if valid.sum() < 3 or not np.isfinite(pred).all():
        raise ValueError("Invalid trajectory or insufficient ground truth")
    x, y = pred[valid, :3, 3], gt[valid, :3, 3]
    rotation, offset = align(x, y)
    residual = x @ rotation.T + offset - y
    dt = np.diff(time)
    pairs = valid[:-1] & valid[1:] & (dt <= 1.5 * np.median(dt))
    if not pairs.any():
        raise ValueError("No consecutive camera pairs")

    def relative(p):
        return np.linalg.inv(p[:-1][pairs]) @ p[1:][pairs]

    delta = np.linalg.inv(relative(gt)) @ relative(pred)
    cosine = (np.trace(delta[:, :3, :3], axis1=1, axis2=2) - 1) / 2
    angles = np.degrees(np.arccos(cosine.clip(-1, 1)))
    aligned = pred.copy()
    aligned[:, :3] = rotation @ pred[:, :3]
    aligned[:, :3, 3] += offset
    return aligned, dict(
        ate_se3_rmse_cm=100 * np.sqrt(np.square(residual).sum(1).mean()),
        rpe_rotation_rmse_deg=np.sqrt(np.square(angles).mean()),
    )


def segments(valid, time):
    dt = np.diff(time)
    gaps = np.r_[True, dt > 1.5 * np.median(dt), True]
    starts = np.flatnonzero(valid & (gaps[:-1] | ~np.r_[False, valid[:-1]]))
    ends = np.flatnonzero(valid & (gaps[1:] | ~np.r_[valid[1:], False])) + 1
    for a, b in zip(starts, ends, strict=True):
        if b - a >= 16:
            yield slice(a, b)


def world_samples(pred, gt, valid, time):
    """HaWoR chunk alignment for joint errors and full-run wrist alignment for RTE."""
    samples = {key: [] for key in ("W", "WA", "RTE", "Accel")}
    for h in range(2):
        for run in segments(valid[:, h], time):
            x, y = pred[run, h], gt[run, h]
            for start in range(0, len(x) - 1, 100):
                p, g = x[start : start + 100], y[start : start + 100]
                for key, n in (("W", 2), ("WA", len(p))):
                    matrix, offset = align(p[:n], g[:n], scale=True)
                    err = np.linalg.norm(p @ matrix.T + offset - g, axis=-1)
                    samples[key].append(1000 * err.mean(1))
            path = np.linalg.norm(np.diff(y[:, 0], axis=0), axis=1).sum()
            if path > 1e-8:
                r, t = align(x[:, 0], y[:, 0])
                samples["RTE"].append(
                    100 * np.linalg.norm(x[:, 0] @ r.T + t - y[:, 0], axis=1) / path
                )
            dt = np.diff(time[run])[:, None, None]
            velocity_error = np.diff(x - y, axis=0) / dt
            accel = 2 * np.diff(velocity_error, axis=0) / (dt[1:] + dt[:-1])
            samples["Accel"].append(np.linalg.norm(accel, axis=-1).mean(1)[1:-1])
    return {k: np.concatenate(v) if v else np.empty(0) for k, v in samples.items()}


def world(joints, poses):
    return np.einsum("tij,thkj->thki", poses[:, :3, :3], joints) + poses[:, None, None, :3, 3]


def score_scene(kernel, hands, poses, gt):
    ids = gt["source_frame_ids"]
    time = gt["timestamps"]
    if len(np.unique(ids)) != len(ids) or not np.all(np.diff(time) > 0):
        raise ValueError("Expected unique frame IDs and increasing timestamps")
    for data in (hands, poses):
        np.testing.assert_array_equal(data["source_frame_ids"], ids)
        np.testing.assert_allclose(data["timestamps"], time - time[0], atol=1e-7)
    p, g = hands["joints3d"], gt["joints3d"]
    if (
        p.shape != g.shape
        or p.shape != (len(ids), 2, 21, 3)
        or not np.isfinite(p[hands["valid"]]).all()
    ):
        raise ValueError("Expected finite predicted MANO joints for each claimed hand")
    k = gt["K"]
    intr = dict(fx=k[:, 0, 0], fy=k[:, 1, 1], cx=k[:, 0, 2], cy=k[:, 1, 2])
    camera, _ = kernel.evaluate_joint_clip(
        p, hands["valid"].astype(np.float32), g, intr, [518, 378]
    )
    aligned, pose = tracking(
        poses["camera_to_world"], gt["camera_to_world"], gt["camera_valid"], time
    )
    x, y = world(p, aligned), world(g, gt["camera_to_world"])
    valid = gt["valid"] & hands["valid"] & gt["camera_valid"][:, None]
    valid &= np.isfinite(x).all((2, 3)) & np.isfinite(y).all((2, 3))
    return camera, world_samples(x, y, valid, time), pose


def aggregate(rows, summarize):
    cameras, worlds, poses = zip(*rows)
    camera = summarize(cameras)
    keys = ("F1", "FAcc", "MPJPE-abs-p", "MPJPE-p", "PA-p", "EPE2D-p", "Jitter")
    pooled = {k: np.concatenate([w[k] for w in worlds]) for k in worlds[0]}
    return dict(
        scenes=len(rows),
        camera={k: float(camera[k]) for k in keys},
        world={k: float(v.mean()) if len(v) else None for k, v in pooled.items()},
        samples={k: len(v) for k, v in pooled.items()},
        tracking={k: float(np.mean([p[k] for p in poses])) for k in poses[0]},
    )
