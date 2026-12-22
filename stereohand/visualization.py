"""Calibrated stereo MANO overlays and trajectory preview."""

import json
from pathlib import Path
import shutil
import subprocess
import cv2
import numpy as np

EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]


def project(x, K):
    q = x @ K.T
    return q[..., :2] / np.maximum(q[..., 2:], 1e-8)


def draw_joints(im, j, K, color):
    xy = project(j, K)
    h, w = im.shape[:2]
    ok = (
        np.isfinite(xy).all(-1)
        & (j[:, 2] > 0.01)
        & (xy[:, 0] > -w)
        & (xy[:, 0] < 2 * w)
        & (xy[:, 1] > -h)
        & (xy[:, 1] < 2 * h)
    )
    xy = (
        np.nan_to_num(xy, nan=-10000, posinf=-10000, neginf=-10000)
        .clip(-10000, 10000)
        .astype(np.int32)
    )
    for a, b in EDGES:
        if ok[a] and ok[b]:
            cv2.line(im, tuple(xy[a]), tuple(xy[b]), color, 1, cv2.LINE_AA)
    for k in np.flatnonzero(ok):
        cv2.circle(im, tuple(xy[k]), 2, color, -1, cv2.LINE_AA)


def mesh(im, verts, faces, K, color):
    uv = project(verts, K)
    h, w = im.shape[:2]
    triangles = uv[faces]
    z = verts[faces, 2]
    good = (z > 0.01).all(1) & np.isfinite(triangles).all((1, 2))
    good &= (
        (triangles[:, :, 0].max(1) >= 0)
        & (triangles[:, :, 0].min(1) < w)
        & (triangles[:, :, 1].max(1) >= 0)
        & (triangles[:, :, 1].min(1) < h)
    )
    ids = np.flatnonzero(good)
    ids = ids[np.argsort(z[ids].mean(1))[::-1]]
    pixels = triangles.clip(-10000, 10000).astype(np.int32)
    over = im.copy()
    for i in ids:
        cv2.fillConvexPoly(over, pixels[i], color, cv2.LINE_AA)
    im[:] = cv2.addWeighted(im, 0.5, over, 0.5, 0)
    # Sparse wireframe preserves texture visibility.
    polys = [pixels[i] for i in ids[::7]]
    if polys:
        cv2.polylines(im, polys, True, tuple(int(v * 0.7) for v in color), 1, cv2.LINE_AA)


def render(sequence, output):
    root = Path(output)
    out = root / "preview"
    out.mkdir(exist_ok=True)
    p = np.load(root / "hands_camera.npz")
    trajectory = np.load(root / "trajectory.npz")["camera_to_world"]
    writer = None
    chosen = set(np.linspace(0, len(sequence) - 1, min(6, len(sequence)), dtype=int))
    tiles = []
    dt = np.diff(sequence.timestamps)
    fps = float(1 / np.median(dt))
    try:
        for f in range(len(sequence)):
            b = sequence.batch([f])
            panels = []
            T = b["T_right_from_left"][0, 0].numpy()
            for eye in (0, 1):
                im = (
                    b["images" if eye == 0 else "right_images"][0, 0]
                    .permute(1, 2, 0)
                    .numpy()[:, :, ::-1]
                    .copy()
                )
                K = b["intrinsics" if eye == 0 else "right_intrinsics"][0, 0].numpy()
                for side, color in enumerate(((240, 190, 40), (40, 160, 250))):
                    if not p["valid"][f, side]:
                        continue
                    v = p["vertices"][f, side]
                    j = p["joints"][f, side]
                    if eye:
                        v = v @ T[:3, :3].T + T[:3, 3]
                        j = j @ T[:3, :3].T + T[:3, 3]
                    mesh(im, v, p["faces"][side], K, color)
                    draw_joints(im, j, K, color)
                cv2.rectangle(im, (0, 0), (im.shape[1], 27), (20, 22, 29), -1)
                cv2.putText(
                    im,
                    f"{'LEFT' if eye == 0 else 'RIGHT'} | frame {f} | source {sequence.source_ids[f]}",
                    (9, 19),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (245, 245, 245),
                    1,
                    cv2.LINE_AA,
                )
                panels.append(im)
            frame = np.concatenate(panels, 1)
            if writer is None:
                writer = cv2.VideoWriter(
                    str(out / "overlay_raw.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (frame.shape[1], frame.shape[0]),
                )
                if not writer.isOpened():
                    raise RuntimeError("Video writer failed")
            writer.write(frame)
            if f in chosen:
                cv2.imwrite(str(out / f"frame_{f:05d}.jpg"), frame)
                tiles.append(cv2.resize(frame, (1036, 378)))
    finally:
        if writer is not None:
            writer.release()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(out / "overlay_raw.mp4"),
                "-c:v",
                "libx264",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out / "overlay.mp4"),
            ],
            check=True,
        )
        (out / "overlay_raw.mp4").unlink()
    else:
        shutil.move(out / "overlay_raw.mp4", out / "overlay.mp4")
    cv2.imwrite(str(out / "overview.jpg"), np.concatenate(tiles, 0))
    payload = {
        "frames": len(sequence),
        "fps": fps,
        "camera_centers_m": trajectory[:, :3, 3].tolist(),
        "world": "first left camera",
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2))
    (out / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>StereoHand</title><style>body{background:#121722;color:#eef;font:16px system-ui;max-width:1100px;margin:30px auto}video,img{width:100%}</style><h1>StereoHand · MANO + SLAM v1</h1><p>Calibrated left/right projections. Cyan: right hand; orange: left hand. World-space meshes use the final globally optimized trajectory.</p><video controls src="overlay.mp4"></video><h2>Sampled frames</h2><img src="overview.jpg">'
    )
    (out / "SUCCESS.json").write_text(json.dumps({"frames": len(sequence), "rendered": True}))
