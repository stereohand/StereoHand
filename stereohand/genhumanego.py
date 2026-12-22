"""Gen-HumanEgo: view2 supervision, view3 features, calibrated virtual cameras."""

from functools import lru_cache
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .storage import read

SYNC_TOLERANCE_NS = 2_000_000


def timestamp(frame):
    return int(frame["source_paths"]["timestamp_ns"])


def match_frames(left, right, tolerance_ns=SYNC_TOLERANCE_NS, allow_unmatched=False):
    """One-to-one nearest timestamp match; never match by exported basename."""
    rt = np.asarray([timestamp(f) for f in right], dtype=np.int64)
    if len(rt) == 0 or np.any(np.diff(rt) <= 0):
        raise ValueError("Right timestamps must be unique and strictly increasing")
    lt = np.asarray([timestamp(f) for f in left], dtype=np.int64)
    if len(lt) == 0 or np.any(np.diff(lt) <= 0):
        raise ValueError("Left timestamps must be unique and strictly increasing")
    hi = np.searchsorted(rt, lt).clip(0, len(rt) - 1)
    lo = (hi - 1).clip(0, len(rt) - 1)
    indices = np.where(abs(rt[lo] - lt) < abs(rt[hi] - lt), lo, hi)
    good = abs(rt[indices] - lt) <= tolerance_ns
    values, counts = np.unique(indices[good], return_counts=True)
    good &= ~np.isin(indices, values[counts > 1])
    if not allow_unmatched and not good.all():
        raise ValueError(
            "Incomplete stereo timestamp pairing within 2ms; do not reuse or invent frames"
        )
    return np.where(good, indices, -1)


def body_from_virtual(frame):
    source = frame["source_paths"]
    values = np.asarray(source["source_camera"]["T_b_c"], dtype=np.float64)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError("Invalid source stereo calibration")
    q = np.asarray(source["virtual_camera"]["Q_new_from_old"], dtype=np.float64)
    if (
        q.shape != (3, 3)
        or not np.allclose(q @ q.T, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(q), 1, atol=1e-5)
    ):
        raise ValueError("Invalid virtual camera rotation")
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(values[3:]).as_matrix() @ q.T
    t[:3, 3] = values[:3]
    return t


def right_from_left(left, right):
    if (
        left["source_paths"]["image_topic"] != "/robot0/sensor/camera2/compressed"
        or right["source_paths"]["image_topic"] != "/robot0/sensor/camera3/compressed"
    ):
        raise ValueError("Expected camera2 left / camera3 right")
    t = np.linalg.solve(body_from_virtual(right), body_from_virtual(left))
    baseline = np.linalg.norm(t[:3, 3])
    if not np.isfinite(t).all() or not 0.001 < baseline < 1:
        raise ValueError("Invalid metric stereo baseline")
    return t


def load_pair(scene):
    return _load_pair(scene["prefix"], scene["right_prefix"], int(scene["frame_count"]))


@lru_cache(maxsize=8)
def _load_pair(prefix_left, prefix_right, frame_count):
    scene = dict(prefix=prefix_left, right_prefix=prefix_right, frame_count=frame_count)
    metas = []
    for key in ("prefix", "right_prefix"):
        prefix = scene[key]
        raw = read(prefix + "/metadata.json")
        receipt = json.loads(read(prefix + "/SUCCESS.json"))
        if (
            not receipt.get("verified_remote_upload")
            or receipt.get("metadata_sha256") != hashlib.sha256(raw).hexdigest()
        ):
            raise ValueError("Unverified or stale Gen-HumanEgo metadata: " + prefix)
        m = json.loads(raw)
        if (
            m["dataset_name"] != "genhumanego"
            or m["units"]["3d"] != "meters"
            or len(m["frames"]) != int(receipt["frames"])
        ):
            raise ValueError("Invalid Gen-HumanEgo metadata contract")
        metas.append(m)
    left, right = metas
    if left["source"]["original_source"] != right["source"]["original_source"]:
        raise ValueError("Cross-episode stereo pair")
    if len(left["frames"]) != int(scene["frame_count"]):
        raise ValueError("Stale left frame count")
    indices = match_frames(left["frames"], right["frames"], allow_unmatched=True)
    if (indices >= 0).sum() < 4:
        raise ValueError("Fewer than four synchronized frame pairs")
    return left, right, indices
