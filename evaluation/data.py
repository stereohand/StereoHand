"""Build the paper targets from the synchronized prepared dataset."""

from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from stereohand.compat import legacy_mano_assets
from stereohand.sequence import PreparedSequence

TIPS = [744, 320, 443, 554, 671]
OPENPOSE_TO_MANO16 = [0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3]


def sequence(row, manifests, storage):
    ds = row["dataset"]
    seq = PreparedSequence(
        manifests / f"{ds}.json", ds, row["scene"].removeprefix(ds + "_"), storage, "B"
    )
    if len(seq) != row["frames"] or any(list(f["image_size_hw"]) != [378, 518] for f in seq.frames):
        raise ValueError(f"Unexpected frame count or resolution for {row['scene']}")
    return seq


def mano_layers(config):
    legacy_mano_assets()
    import smplx

    hand = config["model"]["hand"]
    root = Path(hand.get("mano_model_path", Path(hand["wilor_root"]) / "mano_data"))
    layers = [
        smplx.MANOLayer(str(root), is_rhand=right, use_pca=False, flat_hand_mean=True).eval()
        for right in (False, True)
    ]
    if (layers[0].shapedirs[:, 0] - layers[1].shapedirs[:, 0]).abs().sum() < 1:
        layers[0].shapedirs[:, 0].neg_()
    return layers, root


def canonical_hands(path, layers):
    """Inference stores right/left meshes. EgoHandBench scores left/right joints."""
    with np.load(path) as data:
        vertices = data["vertices"]
        joints = []
        for layer, side in zip(layers, (1, 0), strict=True):
            regressor = layer.J_regressor.detach().double().numpy()
            v = vertices[:, side]
            joints.append(np.concatenate([regressor @ v, v[:, TIPS]], axis=1))
        return dict(
            joints3d=np.stack(joints, axis=1).astype(np.float32),
            valid=data["valid"][:, [1, 0]].astype(bool),
            source_frame_ids=data["source_frame_ids"],
            timestamps=data["timestamps"],
        )


@torch.no_grad()
def ground_truth(seq, layers):
    from smplx.lbs import batch_rodrigues

    if seq.metadata["side_order"] != ["left", "right"]:
        raise ValueError("Expected left/right source annotations")
    frames = seq.frames
    valid = np.array(
        [[f["hands"][side]["hand_valid"] for side in ("left", "right")] for f in frames], bool
    )
    joints = np.full((len(seq), 2, 21, 3), np.nan, np.float32)

    def read(key, field):
        paths = [seq.prefix + "/" + f["paths"][key] for f in frames]
        result = []
        for blob in seq.loader._read_many(paths):
            with np.load(BytesIO(blob)) as data:
                result.append(data[field])
        return np.stack(result)

    params = read("camera_mano", "params_61")
    stored = read("camera_joints", "joints")
    for side, layer in enumerate(layers):
        ids = np.flatnonzero(valid[:, side])
        for start in range(0, len(ids), 128):
            ix = ids[start : start + 128]
            p = torch.as_tensor(params[ix, side], dtype=torch.float32)
            rot = batch_rodrigues(p[:, :48].reshape(-1, 3)).reshape(-1, 16, 3, 3)
            out = layer(global_orient=rot[:, :1], hand_pose=rot[:, 1:], betas=p[:, 48:58])
            offset = p[:, None, 58:61] - out.joints[:, :1]
            j = torch.cat((out.joints[:, :16], out.vertices[:, TIPS]), 1) + offset
            np.testing.assert_allclose(
                j[:, :16].numpy(), stored[ix, side][:, OPENPOSE_TO_MANO16], atol=1e-4, rtol=0
            )
            joints[ix, side] = j.numpy()
    poses = np.full((len(seq), 4, 4), np.nan)
    for i, f in enumerate(frames):
        if f.get("camera_valid") and np.shape(f.get("camera_to_world")) == (4, 4):
            poses[i] = f["camera_to_world"]
    return dict(
        joints3d=joints,
        valid=valid,
        K=np.array([f["intrinsics"] for f in frames]),
        source_frame_ids=seq.source_ids,
        timestamps=seq.timestamps,
        camera_to_world=poses,
        camera_valid=np.isfinite(poses).all((1, 2)),
    )
