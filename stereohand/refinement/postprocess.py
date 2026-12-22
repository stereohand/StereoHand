"""Offline whole-sequence fixed-shape and Savitzky–Golay hand refinement.

Inputs use right/left slots, wrist-centred MANO, image-camera metres and actual
frame timestamps. No ground-truth annotations are read by this module.
"""

from __future__ import annotations

import time
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .shape import stabilize_prediction

DEFAULT_WINDOW_FRAMES = 13


def validate_window_frames(window_frames):
    if type(window_frames) is not int or window_frames < 3 or window_frames % 2 == 0:
        raise ValueError("hand_refinement_window_frames must be an odd integer >= 3")
    return window_frames


def segments(valid, timestamps):
    """Split missing detections and gaps > 1.5 nominal frame intervals."""
    dt = np.diff(timestamps)
    limit = 1.5 * np.median(dt) if len(dt) else float("inf")
    contiguous = (dt > 0) & (dt <= limit)
    starts = np.flatnonzero(valid & np.r_[True, ~valid[:-1] | ~contiguous])
    for start in starts:
        end = start + 1
        while end < len(valid) and valid[end] and contiguous[end - 1]:
            end += 1
        yield start, end


def smooth_hands(xyz, rotations, valid, timestamps, window_frames):
    """Local quadratic fit with actual times and SO(3) tangents."""
    validate_window_frames(window_frames)
    x, r = (
        np.array(xyz, dtype=np.float64, copy=True),
        np.array(rotations, dtype=np.float64, copy=True),
    )
    for hand in range(2):
        for start, end in segments(valid[:, hand], timestamps):
            n = end - start
            window = min(window_frames, n if n % 2 else n - 1)
            if window < 3:
                continue
            for i in range(start, end):
                first = max(start, min(i - window // 2, end - window))
                ix = np.arange(first, first + window)
                dt = timestamps[ix] - timestamps[i]
                weights = np.linalg.pinv(np.stack([np.ones_like(dt), dt, dt**2], axis=1))[0]
                x[i, hand] = weights @ xyz[ix, hand]
                for joint in range(rotations.shape[2]):
                    anchor = rotations[i, hand, joint]
                    tangent = Rotation.from_matrix(
                        anchor.T @ rotations[ix, hand, joint]
                    ).as_rotvec()
                    r[i, hand, joint] = anchor @ Rotation.from_rotvec(weights @ tangent).as_matrix()
    return x, r


def sg5_both(xyz, rotations, valid, timestamps):
    return smooth_hands(xyz, rotations, valid, timestamps, 5)


def refine_hands_reference(
    prediction,
    timestamps,
    mano_model_path,
    *,
    wilor_root,
    mano_left_basis,
    fix_shape=True,
    smooth=True,
    window_frames=DEFAULT_WINDOW_FRAMES,
):
    """Whole-sequence per-hand beta alignment followed by temporal smoothing."""
    from .mano import load_mano

    validate_window_frames(window_frames)
    started = time.perf_counter()
    valid = np.asarray(prediction["valid"], bool)
    ts = np.asarray(timestamps, dtype=np.float64)
    if ts.shape != (len(valid),) or not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
        raise ValueError("Require finite, strictly increasing timestamps [T]")
    if fix_shape:
        q, _, _, shape_report = stabilize_prediction(
            prediction, mano_model_path, wilor_root=wilor_root, mano_left_basis=mano_left_basis
        )
    else:
        q = {k: np.array(v, copy=True) for k, v in prediction.items()}
        shape_report = None
    if smooth:
        xyz = q["camera_joints"][:, :, 0].copy()
        rotations = np.concatenate([q["camera_global_orient"][:, :, None], q["hand_pose"]], axis=2)
        xyz, rotations = smooth_hands(xyz, rotations, valid, ts, window_frames)
        for hand in range(2):
            model = load_mano(mano_model_path, hand, wilor_root, mano_left_basis)
            ids = np.flatnonzero(valid[:, hand])
            for start in range(0, len(ids), 128):
                ix = ids[start : start + 128]
                with torch.no_grad():
                    out = model(
                        global_orient=torch.tensor(rotations[ix, hand, :1], dtype=torch.float64),
                        hand_pose=torch.tensor(rotations[ix, hand, 1:], dtype=torch.float64),
                        betas=torch.tensor(q["betas"][ix, hand], dtype=torch.float64),
                        pose2rot=False,
                    )
                j, v = out.joints.numpy(), out.vertices.numpy()
                q["camera_joints"][ix, hand] = j - j[:, :1] + xyz[ix, hand, None]
                q["camera_vertices"][ix, hand] = v - j[:, :1] + xyz[ix, hand, None]
            q["camera_translation"][ids, hand] = xyz[ids, hand]
            q["camera_global_orient"][ids, hand] = rotations[ids, hand, 0]
            q["hand_pose"][ids, hand] = rotations[ids, hand, 1:]
    report = dict(
        enabled=True,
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
        shape=shape_report,
        smoothing_window_frames=window_frames,
        polynomial_order=2,
        gap_policy="missing detections or >1.5 median frame intervals",
        input_valid_hands=int(valid.sum()),
        camera_trajectory_unchanged=True,
        joint_lsp=False,
        seconds=time.perf_counter() - started,
        causal=False,
        gt_used=False,
    )
    return q, report


def refine_hands(
    prediction,
    timestamps,
    mano_model_path,
    *,
    wilor_root,
    mano_left_basis,
    fix_shape=True,
    smooth=True,
    backend="auto",
    frame_batch=128,
    window_frames=DEFAULT_WINDOW_FRAMES,
):
    """Fixed beta and SG13 by default; select CUDA when available."""
    validate_window_frames(window_frames)
    if backend not in ("auto", "cuda", "cpu"):
        raise ValueError("backend must be auto, cuda, or cpu")
    required = {
        "valid",
        "betas",
        "camera_global_orient",
        "hand_pose",
        "camera_translation",
        "camera_joints",
        "camera_vertices",
    }
    if not required <= prediction.keys():
        raise ValueError(f"Missing fields: {sorted(required - prediction.keys())}")
    if any(k.startswith("world_") for k in prediction):
        raise ValueError("Pass camera-space geometry")
    valid = np.asarray(prediction["valid"], bool)
    n = len(valid)
    ts = np.asarray(timestamps, np.float64)
    if (
        n < 1
        or valid.shape != (n, 2)
        or ts.shape != (n,)
        or not np.isfinite(ts).all()
        or np.any(np.diff(ts) <= 0)
    ):
        raise ValueError("Require valid [T,2] and strictly increasing finite timestamps [T]")
    shapes = dict(
        betas=(n, 2, 10),
        camera_global_orient=(n, 2, 3, 3),
        hand_pose=(n, 2, 15, 3, 3),
        camera_translation=(n, 2, 3),
        camera_joints=(n, 2, 21, 3),
        camera_vertices=(n, 2, 778, 3),
    )
    for key, shape in shapes.items():
        value = np.asarray(prediction[key])
        if value.shape != shape or not np.isfinite(value[valid]).all():
            raise ValueError(f"Invalid {key} shape or valid-slot values")
    if type(frame_batch) is not int or frame_batch < 1:
        raise ValueError("frame_batch must be positive")
    options = dict(
        wilor_root=wilor_root,
        mano_left_basis=mano_left_basis,
        fix_shape=fix_shape,
        smooth=smooth,
        window_frames=window_frames,
    )
    if backend == "cuda" or (backend == "auto" and torch.cuda.is_available()):
        from .gpu import refine_hands_gpu

        return refine_hands_gpu(prediction, ts, mano_model_path, frame_batch=frame_batch, **options)
    q, report = refine_hands_reference(prediction, ts, mano_model_path, **options)
    report["backend"] = "cpu_reference"
    return q, report
