"""KF absolute poses, non-KF poses relative to their reference KF."""

import numpy as np


class PoseStore:
    def __init__(self):
        self.frames = {}
        self.last_keyframe = None

    def add_root(self, frame):
        if self.frames:
            raise ValueError("Root already exists")
        self.frames[frame] = {
            "keyframe": True,
            "T_world": np.eye(4).tolist(),
            "parent_keyframe": None,
        }
        self.last_keyframe = frame

    def add(self, frame, reference, relative, keyframe=False):
        if frame in self.frames:
            raise ValueError("Duplicate frame")
        if not self.frames[reference]["keyframe"]:
            raise ValueError("Reference must be KF")
        relative = np.asarray(relative, dtype=np.float64)
        if relative.shape != (4, 4) or not np.isfinite(relative).all():
            raise ValueError("Invalid relative pose")
        if keyframe:
            self.frames[frame] = {
                "keyframe": True,
                "T_world": (self.world(reference) @ relative).tolist(),
                "parent_keyframe": reference,
            }
            self.last_keyframe = frame
        else:
            self.frames[frame] = {
                "keyframe": False,
                "reference_keyframe": reference,
                "T_relative": relative.tolist(),
            }

    def world(self, frame):
        d = self.frames[frame]
        return (
            np.asarray(d["T_world"])
            if d["keyframe"]
            else self.world(d["reference_keyframe"]) @ np.asarray(d["T_relative"])
        )

    def update_keyframe(self, frame, pose):
        if not self.frames[frame]["keyframe"]:
            raise ValueError("Not KF")
        self.frames[frame]["T_world"] = np.asarray(pose).tolist()


def commit_or_fallback(initial_T, initial_scale, optimized_T, optimized_scale, receipt):
    """No partial pose/scale update escapes on a failed/non-converged solve."""
    import torch

    good = bool(
        receipt.get("accepted")
        and receipt.get("converged")
        and receipt.get("invalid_projections", 0) == 0
        and torch.isfinite(optimized_T).all()
        and torch.isfinite(optimized_scale).all()
    )
    if not good:
        return initial_T.clone(), initial_scale.clone(), True
    return optimized_T, optimized_scale, False
