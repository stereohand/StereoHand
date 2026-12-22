"""Calibrated stereo input adapters; reconstruction never consumes hand/pose GT."""

import json
import os
from pathlib import Path
import cv2
import numpy as np
import torch


def validate_calibration(K, T):
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1]) <= 0
        or not np.allclose(K[2], [0, 0, 1])
    ):
        raise ValueError("Intrinsics must be finite pinhole 3x3 matrices")
    if not np.allclose([K[0, 1], K[1, 0]], [0, 0]):
        raise ValueError("SLAM v1 requires zero-skew pinhole intrinsics")
    if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
        raise ValueError("T_right_from_left must be a finite 4x4 transform")
    if not np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-4) or not np.isclose(
        np.linalg.det(T[:3, :3]), 1, atol=1e-4
    ):
        raise ValueError("Stereo extrinsics must have a proper rotation")
    if np.linalg.norm(T[:3, 3]) <= 1e-6:
        raise ValueError("Metric stereo baseline must be nonzero")


def _basis(batch, basis, n):
    if basis not in ("A", "B"):
        raise ValueError("Specify mano_left_basis A or B explicitly")
    batch["mano_left_basis_b"] = torch.full((1, n), basis == "B", dtype=torch.bool)
    return batch


class LocalSequence:
    """JSON: shared calibration plus synchronized image-path records."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.spec = json.loads(self.path.read_text())
        self.frames = self.spec["frames"]
        self.name = self.spec.get("name", self.path.stem)
        self.dataset = "local"
        self.basis = self.spec["mano_left_basis"]
        self._cache = {}
        if len(self.frames) < 2:
            raise ValueError("At least two stereo timestamps are required")
        self.timestamps = np.array([f["timestamp_seconds"] for f in self.frames], float)
        if not np.isfinite(self.timestamps).all() or not (np.diff(self.timestamps) > 0).all():
            raise ValueError("Synchronized timestamps must be finite and strictly increasing")
        self.source_ids = np.array(
            [f.get("frame_id", i) for i, f in enumerate(self.frames)], np.int64
        )
        self.provenance = {
            "adapter": "local",
            "name": self.name,
            "mano_left_basis": self.basis,
            "gt_used": False,
        }
        for f in self.frames:
            for k in ("intrinsics", "right_intrinsics"):
                validate_calibration(
                    f.get(k, self.spec.get(k)),
                    f.get("T_right_from_left", self.spec.get("T_right_from_left")),
                )

    def __len__(self):
        return len(self.frames)

    def _image(self, path, grayscale=False):
        path = Path(os.path.expandvars(path)).expanduser()
        if not path.is_absolute():
            path = self.path.parent / path
        x = cv2.imread(str(path), 0 if grayscale else 1)
        if x is None:
            raise FileNotFoundError(path)
        return x if grayscale else x[:, :, ::-1].copy()

    def batch(self, ids):
        left = []
        right = []
        K = []
        KR = []
        T = []
        support = []
        for i in ids:
            f = self.frames[i]
            if i not in self._cache:
                a = self._image(f["left_image"])
                b = self._image(f["right_image"])
                if a.shape != b.shape:
                    raise ValueError("Left/right image dimensions differ")
                s = (
                    self._image(f["right_support"], True) > 0
                    if f.get("right_support")
                    else np.ones(a.shape[:2], bool)
                )
                if s.shape != a.shape[:2]:
                    raise ValueError("Right support dimensions differ")
                self._cache[i] = (a, b, s)
            a, b, s = self._cache[i]
            left.append(a)
            right.append(b)
            support.append(s)
            K.append(f.get("intrinsics", self.spec.get("intrinsics")))
            KR.append(f.get("right_intrinsics", self.spec.get("right_intrinsics")))
            T.append(f.get("T_right_from_left", self.spec.get("T_right_from_left")))
        batch = {
            "images": torch.from_numpy(np.stack(left)).permute(0, 3, 1, 2)[None],
            "right_images": torch.from_numpy(np.stack(right)).permute(0, 3, 1, 2)[None],
            "intrinsics": torch.tensor(np.array(K), dtype=torch.float32)[None],
            "right_intrinsics": torch.tensor(np.array(KR), dtype=torch.float32)[None],
            "T_right_from_left": torch.tensor(np.array(T), dtype=torch.float32)[None],
            "right_support": torch.from_numpy(np.stack(support))[None, :, None],
            "source_frame_ids": torch.tensor(self.source_ids[ids])[None],
            "ids": torch.tensor([ids]),
        }
        return _basis(batch, self.basis, len(ids))


class PreparedSequence:
    """Use StereoHand's synchronized dataset receipts, without loading hand labels."""

    def __init__(self, manifest, dataset, scene, storage_config, mano_left_basis):
        from .dataloader import StereoLoader

        os.environ["STEREOHAND_STORAGE_CONFIG"] = str(storage_config)
        self.loader = StereoLoader(None, [str(manifest)])
        self.dataset = dataset
        self.name = scene
        if (dataset, scene) not in self.loader.scene_specs:
            raise ValueError(f"Scene {scene!r} for {dataset!r} missing from {manifest}")
        if dataset == "genhumanego":
            self.prefix = self.loader.scene_specs[(dataset, scene)]["prefix"]
            self.metadata, _, pairing = self.loader._scene(dataset, scene)
            self.left_indices = np.flatnonzero(pairing >= 0)
        else:
            self.prefix, self.metadata, _ = self.loader._scene(dataset, scene)
            self.left_indices = np.arange(len(self.metadata["frames"]))
        self.frames = [self.metadata["frames"][i] for i in self.left_indices]
        if len(self.frames) < 2:
            raise ValueError("At least two stereo pairs are required")
        self.basis = mano_left_basis
        self.timestamps = (
            np.array([f["source_paths"]["timestamp_ns"] for f in self.frames], np.int64)
            - int(self.frames[0]["source_paths"]["timestamp_ns"])
        ) / 1e9
        if not np.isfinite(self.timestamps).all() or not (np.diff(self.timestamps) > 0).all():
            raise ValueError("Invalid sequence timestamps")
        self.source_ids = np.array([f["frame_id"] for f in self.frames], np.int64)
        self._cache = {}
        self.provenance = {
            "adapter": "prepared",
            "dataset": dataset,
            "scene": scene,
            "mano_left_basis": self.basis,
            "gt_used_in_inference": False,
            "preprocessing": "existing prepared virtual-camera images",
        }

    def __len__(self):
        return len(self.frames)

    def batch(self, ids):
        missing = [i for i in ids if i not in self._cache]
        if missing:
            fs = [self.frames[i] for i in missing]
            raw = self.loader._read_many([self.prefix + "/" + f["paths"]["image"] for f in fs])
            im = np.stack(
                [cv2.imdecode(np.frombuffer(x, np.uint8), 1)[:, :, ::-1].copy() for x in raw]
            )
            b = {
                "images": torch.from_numpy(im).permute(0, 3, 1, 2)[None],
                "intrinsics": torch.tensor([[f["intrinsics"] for f in fs]], dtype=torch.float32),
                "source_frame_ids": torch.tensor([self.source_ids[missing].tolist()]),
                "ids": torch.from_numpy(self.left_indices[missing])[None],
                "dataset_name": [self.dataset],
                "seq_name": [self.name],
            }
            b = self.loader.attach(b)
            b["ids"] = torch.tensor([missing])
            for j, i in enumerate(missing):
                self._cache[i] = {k: v[:, j : j + 1] for k, v in b.items() if torch.is_tensor(v)}
        batch = {k: torch.cat([self._cache[i][k] for i in ids], 1) for k in self._cache[ids[0]]}
        return _basis(batch, self.basis, len(ids))
