"""Camera-space hand predictions and final-trajectory world export."""

import numpy as np


def transform_points(points, poses):
    return np.einsum("fij,fskj->fski", poses[:, :3, :3], points) + poses[:, :3, 3][:, None, None]


def hand_presence(geometry_valid, masks):
    return geometry_valid & (masks > 0.9).any(axis=(-1, -2))


class HandResults:
    def __init__(self):
        self.frames = {}

    def add(self, ids, pred):
        m = pred["mano"]
        mask = pred["mask"]
        if m.get("camera_output_space") != "image_camera":
            raise ValueError("Hand geometry must be in the left image camera")

        def cpu(x):
            return x.detach().cpu().numpy()[0]

        a = {
            "joints": cpu(m["pred_keypoints_3d_camera"]),
            "vertices": cpu(m["pred_vertices_camera"]),
            "geometry_valid": cpu(m["geometry_crop_valid"]),
            "mask": cpu(mask["pred_hand_masks"]) > 0.9,
            "boxes": cpu(mask["pred_hand_boxes"]),
            "betas": cpu(m["pred_mano_params"]["betas"]),
            "hand_pose": cpu(m["pred_mano_params"]["hand_pose"]),
            "global_orient_camera": cpu(m["pred_global_orient_camera"]),
        }
        for key in (
            "pred_keypoints_2d",
            "mano_virtual_rotations",
            "mano_crop_intrinsics",
            "lsp_valid_mask",
        ):
            a[key] = cpu(m[key])
        a["valid"] = hand_presence(a["geometry_valid"], a["mask"])
        for j, fid in enumerate(ids):
            if fid not in self.frames:
                self.frames[fid] = {k: v[j].copy() for k, v in a.items()}

    def export(self, out, poses, source_ids, timestamps, faces):
        ids = sorted(self.frames)
        if ids != list(range(len(poses))):
            raise ValueError("Missing hand frames")
        a = {k: np.stack([self.frames[i][k] for i in ids]) for k in self.frames[ids[0]]}
        a["wrist_translation_camera"] = a["joints"][:, :, 0].copy()
        world = dict(
            joints=transform_points(a["joints"], poses),
            vertices=transform_points(a["vertices"], poses),
            global_orient=poses[:, :3, :3][:, None, None] @ a["global_orient_camera"],
            hand_pose=a["hand_pose"],
            betas=a["betas"],
            valid=a["valid"],
        )
        world["wrist_translation"] = world["joints"][:, :, 0].copy()
        for values in (a, world):
            if not np.isfinite(values["joints"][values["valid"]]).all():
                raise ValueError("Nonfinite valid MANO geometry")
        np.savez_compressed(
            out / "hands_camera.npz",
            **a,
            source_frame_ids=source_ids,
            timestamps=timestamps,
            faces=faces,
        )
        np.savez_compressed(
            out / "hands_world.npz",
            **world,
            source_frame_ids=source_ids,
            timestamps=timestamps,
            faces=faces,
            camera_to_world=poses,
        )


class MotionScores:
    """Use frozen v1 scores for regression or the selector's online static masks."""

    def __init__(self, online_masks, frozen=None):
        self.masks = online_masks
        self.frozen = frozen

    def __getitem__(self, index):
        frame, eye, pixels = index
        if self.frozen is not None:
            # Cache whole frame scores on the requesting device, not one copy
            # per edge or a CPU round trip of every pixel index.
            if not hasattr(self, "_cache"):
                self._cache = {}
            key = (frame, str(pixels.device))
            if key not in self._cache:
                self._cache[key] = self.frozen[frame].to(pixels.device)
            return self._cache[key][eye, pixels]
        mask = self.masks[frame]
        if mask.device != pixels.device:
            mask = mask.to(pixels.device)
        return (~mask[eye, pixels]).float()
