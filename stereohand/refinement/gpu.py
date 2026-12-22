"""CUDA beta and Savitzky–Golay refinement adapted from InfiniHand commit
37e0a7d2c30f5fdda16af11bce67759c3b4b8f62, infinihand/_postprocess_gpu.py.
Only shape statistics, SO(3), segment smoothing and MANO decoding are included.
StereoHand retains its explicit left-hand basis and final trajectory export.
"""

import time
import numpy as np
import torch
from .postprocess import DEFAULT_WINDOW_FRAMES, segments, validate_window_frames
from .mano import load_mano


def rotvec(R: torch.Tensor) -> torch.Tensor:
    """Convert [..., 3, 3] rotation matrices to principal SO(3) log vectors."""
    # Markley matrix-to-quaternion conversion (SciPy convention, scalar last).
    d = R.diagonal(dim1=-2, dim2=-1)
    tr = d.sum(-1)
    choice = torch.cat((d, tr[..., None]), -1).argmax(-1)
    cand = []
    for i in range(3):
        j = (i + 1) % 3
        k = (j + 1) % 3
        q = torch.empty((*R.shape[:-2], 4), device=R.device, dtype=R.dtype)
        q[..., i] = 1 - tr + 2 * d[..., i]
        q[..., j] = R[..., j, i] + R[..., i, j]
        q[..., k] = R[..., k, i] + R[..., i, k]
        q[..., 3] = R[..., k, j] - R[..., j, k]
        cand.append(q)
    cand.append(
        torch.stack(
            (
                R[..., 2, 1] - R[..., 1, 2],
                R[..., 0, 2] - R[..., 2, 0],
                R[..., 1, 0] - R[..., 0, 1],
                1 + tr,
            ),
            -1,
        )
    )
    q = (
        torch.stack(cand, -2)
        .gather(-2, choice[..., None, None].expand(*choice.shape, 1, 4))
        .squeeze(-2)
    )
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-30)
    q = torch.where(q[..., 3:] < 0, -q, q)
    s = torch.linalg.vector_norm(q[..., :3], dim=-1)
    angle = 2 * torch.atan2(s, q[..., 3])
    scale = torch.where(
        angle < 1e-3,
        2 + angle**2 / 12 + 7 * angle**4 / 2880,
        angle / s.clamp_min(1e-30),
    )
    return q[..., :3] * scale[..., None]


def expmap(v: torch.Tensor) -> torch.Tensor:
    """Convert [..., 3] SO(3) log vectors to rotation matrices stably near zero."""
    theta = torch.linalg.vector_norm(v, dim=-1)
    a = torch.sinc(theta / torch.pi)
    b = 0.5 * torch.sinc(theta / (2 * torch.pi)) ** 2
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    M = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(*v.shape[:-1], 3, 3)
    return (
        torch.eye(3, device=v.device, dtype=v.dtype)
        + a[..., None, None] * M
        + b[..., None, None] * (M @ M)
    )


def fixed_betas(betas, valid):
    """FP64 median/MAD; NumPy-compatible median for even sample counts."""
    fixed = betas.clone()
    reports = []
    for hand in range(2):
        ids = np.flatnonzero(valid[:, hand])
        ix = torch.as_tensor(ids, device=betas.device, dtype=torch.long)
        info = dict(
            hand=("right", "left")[hand],
            usable_frames=len(ids),
            invalid_or_nonfinite_frames=len(valid) - len(ids),
        )
        if not len(ids):
            info.update(
                method="unchanged_no_valid_samples",
                retained_frames=0,
                rejected_frames=0,
                fixed_betas=None,
            )
        else:
            x = betas[ix, hand].double()
            center = torch.quantile(x, 0.5, dim=0)
            scale = (1.4826 * torch.quantile((x - center).abs(), 0.5, dim=0)).clamp_min(0.001)
            keep = ((x - center).abs() / scale).amax(-1) <= 3.5
            kept = keep.sum()
            value = torch.where(
                (kept > 0) & (len(ids) >= 5), (x * keep[:, None]).sum(0) / kept.clamp_min(1), center
            )
            fixed[ix, hand] = value.to(fixed.dtype)
            info.update(fixed_betas=value, median=center, mad_scale=scale, retained_frames=kept)
        reports.append(info)
    return fixed, reports


def smooth_hands_torch(xyz, rotations, valid, timestamps, window_frames):
    """Batched FP64 polynomial fits and SO(3) smoothing on the input device."""
    validate_window_frames(window_frames)
    xyz, rotations = xyz.double(), rotations.double()
    smoothx, smoothr = xyz.clone(), rotations.clone()
    t = torch.as_tensor(timestamps, device=xyz.device, dtype=torch.float64)
    for hand in range(2):
        for window in range(3, min(window_frames, len(valid)) + 1, 2):
            rows, windows = [], []
            for start, end in segments(valid[:, hand], timestamps):
                w = min(window_frames, (end - start) if (end - start) % 2 else (end - start) - 1)
                if w != window:
                    continue
                for i in range(start, end):
                    first = max(start, min(i - w // 2, end - w))
                    rows.append(i)
                    windows.append(list(range(first, first + w)))
            if not rows:
                continue
            ii = torch.as_tensor(rows, device=xyz.device, dtype=torch.long)
            jj = torch.as_tensor(windows, device=xyz.device, dtype=torch.long)
            dt = t[jj] - t[ii, None]
            weights = torch.linalg.pinv(torch.stack((torch.ones_like(dt), dt, dt**2), -1))[:, 0]
            smoothx[ii, hand] = (weights[:, :, None] * xyz[jj, hand]).sum(1)
            anchor = rotations[ii, hand]
            relative = anchor[:, None].transpose(-1, -2) @ rotations[jj, hand]
            smoothr[ii, hand] = anchor @ expmap(
                (weights[:, :, None, None] * rotvec(relative)).sum(1)
            )
    return smoothx, smoothr


def sg5_torch(xyz, rotations, valid, timestamps, window_frames=5):
    return smooth_hands_torch(xyz, rotations, valid, timestamps, window_frames)


@torch.inference_mode()
@torch.autocast(device_type="cuda", enabled=False)
def refine_hands_gpu(
    prediction,
    timestamps,
    mano_model_path,
    *,
    wilor_root,
    mano_left_basis,
    fix_shape=True,
    smooth=True,
    frame_batch=128,
    device="cuda",
    window_frames=DEFAULT_WINDOW_FRAMES,
):
    """One upload/download boundary; FP64 geometry, preserved output dtypes."""
    if type(frame_batch) is not int or frame_batch < 1:
        raise ValueError("frame_batch must be positive")
    validate_window_frames(window_frames)
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("CUDA refinement requires a CUDA device")
    valid = np.asarray(prediction["valid"], bool)
    ts = np.asarray(timestamps, np.float64)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    events = []

    def mark(name):
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(device))
        events.append((name, event))

    mark("begin")
    q = {k: torch.as_tensor(v, device=device).clone() for k, v in prediction.items()}
    mark("upload")
    models = [
        load_mano(mano_model_path, h, wilor_root, mano_left_basis).to(device)
        if valid[:, h].any()
        else None
        for h in range(2)
    ]
    mark("model_setup")
    if fix_shape:
        q["betas"], shape_reports = fixed_betas(q["betas"], valid)
    else:
        shape_reports = None
    errors = [[], []]
    if fix_shape:
        for h, model in enumerate(models):
            ids = np.flatnonzero(valid[:, h])
            for first in range(0, len(ids), frame_batch):
                ix = torch.as_tensor(
                    ids[first : first + frame_batch], device=device, dtype=torch.long
                )
                go = q["camera_global_orient"][ix, h, None].double()
                hp = q["hand_pose"][ix, h].double()
                wrist = q["camera_joints"][ix, h, :1].double()
                oldbeta = torch.as_tensor(
                    prediction["betas"][ids[first : first + frame_batch], h],
                    device=device,
                    dtype=torch.float64,
                )
                old = model(global_orient=go, hand_pose=hp, betas=oldbeta, pose2rot=False)
                j, v = (
                    old.joints - old.joints[:, :1] + wrist,
                    old.vertices - old.joints[:, :1] + wrist,
                )
                errors[h].append(
                    torch.maximum(
                        (j - q["camera_joints"][ix, h]).abs().max(),
                        (v - q["camera_vertices"][ix, h]).abs().max(),
                    )
                )
                # Smoothing consumes only the unchanged wrist/rotations; its final decode
                # directly uses fixed beta, so an intermediate mesh is unnecessary.
                if not smooth:
                    out = model(
                        global_orient=go,
                        hand_pose=hp,
                        betas=q["betas"][ix, h].double(),
                        pose2rot=False,
                    )
                    q["camera_joints"][ix, h] = (out.joints - out.joints[:, :1] + wrist).to(
                        q["camera_joints"].dtype
                    )
                    q["camera_vertices"][ix, h] = (out.vertices - out.joints[:, :1] + wrist).to(
                        q["camera_vertices"].dtype
                    )
    mark("shape_and_decode_check")
    if smooth:
        rotations = torch.cat((q["camera_global_orient"][:, :, None], q["hand_pose"]), 2)
        xyz, rotations = smooth_hands_torch(
            q["camera_joints"][:, :, 0], rotations, valid, ts, window_frames
        )
        mark(f"sg{window_frames}")
        for h, model in enumerate(models):
            ids = torch.as_tensor(np.flatnonzero(valid[:, h]), device=device, dtype=torch.long)
            for first in range(0, len(ids), frame_batch):
                ix = ids[first : first + frame_batch]
                out = model(
                    global_orient=rotations[ix, h, :1],
                    hand_pose=rotations[ix, h, 1:],
                    betas=q["betas"][ix, h].double(),
                    pose2rot=False,
                )
                q["camera_joints"][ix, h] = (out.joints - out.joints[:, :1] + xyz[ix, h, None]).to(
                    q["camera_joints"].dtype
                )
                q["camera_vertices"][ix, h] = (
                    out.vertices - out.joints[:, :1] + xyz[ix, h, None]
                ).to(q["camera_vertices"].dtype)
            q["camera_translation"][ids, h] = xyz[ids, h].to(q["camera_translation"].dtype)
            q["camera_global_orient"][ids, h] = rotations[ids, h, 0].to(
                q["camera_global_orient"].dtype
            )
            q["hand_pose"][ids, h] = rotations[ids, h, 1:].to(q["hand_pose"].dtype)
    mark("final_decode")
    max_errors = [float(torch.stack(e).max()) if e else 0.0 for e in errors]
    if max(max_errors) > 2e-5 or not np.isfinite(max_errors).all():
        raise ValueError(f"MANO reconstruction mismatch: {max_errors} m")
    if shape_reports is not None:
        for h, info in enumerate(shape_reports):
            if info["fixed_betas"] is None:
                continue
            for k in ("fixed_betas", "median", "mad_scale"):
                info[k] = info[k].cpu().tolist()
            info["retained_frames"] = int(info["retained_frames"])
            info["rejected_frames"] = info["usable_frames"] - info["retained_frames"]
            info["method"] = (
                "median_fallback_fewer_than_5_samples"
                if info["usable_frames"] < 5
                else "mad_filtered_mean"
                if info["retained_frames"]
                else "median_fallback_no_inliers"
            )
            info["original_decode_max_error_m"] = max_errors[h]
    result = {k: v.cpu().numpy() for k, v in q.items()}
    mark("download")
    torch.cuda.synchronize(device)
    report = dict(
        enabled=True,
        backend=f"cuda_beta_sg{window_frames}",
        frame_batch=frame_batch,
        method="_".join(
            name for name, on in [("beta", fix_shape), (f"sg{window_frames}", smooth)] if on
        )
        or "raw",
        order=[
            name
            for name, on in [
                ("whole-sequence per-hand fixed beta", fix_shape),
                (f"SG{window_frames} wrist and SO3 pose", smooth),
            ]
            if on
        ],
        shape=shape_reports,
        smoothing_window_frames=window_frames,
        polynomial_order=2,
        gap_policy="missing detections or >1.5 median frame intervals",
        input_valid_hands=int(valid.sum()),
        camera_trajectory_unchanged=True,
        joint_lsp=False,
        causal=False,
        gt_used=False,
        max_decode_error_m=max(max_errors),
        seconds=time.perf_counter() - started,
        stage_ms={
            events[i][0]: events[i - 1][1].elapsed_time(events[i][1]) for i in range(1, len(events))
        },
        peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
    )
    return result, report
