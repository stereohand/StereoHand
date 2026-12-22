"""Export refined and raw hands without changing the SLAM trajectory."""

import json
from pathlib import Path
import numpy as np
from .postprocess import DEFAULT_WINDOW_FRAMES, refine_hands
from ..hand_results import transform_points


def prediction_dict(a):
    p = {k: a[k] for k in ("valid", "betas", "hand_pose")}
    p.update(
        camera_joints=a["joints"],
        camera_vertices=a["vertices"],
        camera_global_orient=a["global_orient_camera"].squeeze(2),
        camera_translation=a["joints"][:, :, 0],
    )
    return p


def export(a, p, poses, path):
    camera = {k: np.array(v, copy=True) for k, v in a.items()}
    camera.update(
        joints=p["camera_joints"],
        vertices=p["camera_vertices"],
        betas=p["betas"],
        hand_pose=p["hand_pose"],
        global_orient_camera=p["camera_global_orient"][:, :, None],
        wrist_translation_camera=p["camera_joints"][:, :, 0],
    )
    path.mkdir(exist_ok=False)
    np.savez_compressed(path / "hands_camera.npz", **camera)
    np.savez_compressed(
        path / "hands_world.npz",
        joints=transform_points(p["camera_joints"], poses),
        vertices=transform_points(p["camera_vertices"], poses),
        valid=p["valid"],
        betas=p["betas"],
        hand_pose=p["hand_pose"],
        global_orient=(poses[:, :3, :3][:, None] @ p["camera_global_orient"])[:, :, None],
        wrist_translation=transform_points(p["camera_joints"], poses)[:, :, 0],
        camera_to_world=poses,
        timestamps=a["timestamps"],
        source_frame_ids=a["source_frame_ids"],
        faces=a["faces"],
    )


def refine_in_place(
    root,
    poses,
    modelpath,
    wilor_root,
    basis,
    *,
    backend="auto",
    frame_batch=128,
    window_frames=DEFAULT_WINDOW_FRAMES,
):
    """Preserve raw exports and write beta-aligned, smoothed hands."""
    root = Path(root)
    a = dict(np.load(root / "hands_camera.npz"))
    p = prediction_dict(a)
    q, report = refine_hands(
        p,
        a["timestamps"],
        modelpath,
        wilor_root=wilor_root,
        mano_left_basis=basis,
        backend=backend,
        frame_batch=frame_batch,
        window_frames=window_frames,
    )
    temporary = root / "refined_export"
    export(a, q, poses, temporary)
    for name in ("hands_camera", "hands_world"):
        (root / (name + ".npz")).rename(root / (name + "_raw.npz"))
        (temporary / (name + ".npz")).rename(root / (name + ".npz"))
    temporary.rmdir()
    (root / "POSTPROCESS.json").write_text(json.dumps(report, indent=2))
    return report
