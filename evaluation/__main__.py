"""Generate compact predictions or score a complete paper split."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from stereohand.infer import load_config
from .data import canonical_hands, ground_truth, mano_layers, sequence
from .metrics import aggregate, score_scene

SCENES = Path(__file__).with_name("scenes.json")


def profile(config, slam):
    return dict(
        config,
        n_his=4 if slam else 3,
        n_new=12 if slam else 13,
        matching_build="lazy",
        matching_backend="mast3r_fp16",
        keyframe_coverage_backend="torch",
        motion_cache=None,
        matching_radius=3,
        matching_dilation=1,
        slam_only=slam,
        hand_refinement=not slam,
        hand_refinement_window_frames=13,
        hand_refinement_backend="cuda",
        loop=False,
        keyframe_threshold=0.333,
        keyframe_topology="core_aux",
        keyframe_persistence="all",
        keyframe_denominator="valid_static",
        global_ba_policy="window",
        ba_backend="cuda",
        local_ba_backend="cuda",
    )


def predict(seq, config, root, layers):
    from stereohand.reconstruction import reconstruct

    root.mkdir(parents=True, exist_ok=True)
    for slam, name in [(False, "hands"), (True, "trajectory")]:
        target = root / f"{name}.npz"
        if target.exists():
            continue
        with TemporaryDirectory(dir=root) as scratch:
            run = Path(scratch) / "run"
            reconstruct(seq, profile(config, slam), run)
            if slam:
                (run / "trajectory.npz").replace(target)
            else:
                hands = canonical_hands(run / "hands_camera.npz", layers)
                np.savez_compressed(run / "joints.npz", **hands)
                (run / "joints.npz").replace(target)


def main():
    parser = argparse.ArgumentParser(prog="python -m evaluation", description=__doc__)
    parser.add_argument("stage", choices=("predict", "score"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--storage", type=Path, help="Storage config for remote data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", help="Single prefixed scene ID for debugging")
    args = parser.parse_args()
    config = load_config(args.config)
    model = config["model"]
    if (model.get("mano_step"), model.get("mask_step")) != (110000, 75000):
        parser.error("Use the unpacked v1 checkpoint (MANO 110k and Mask 75k)")
    rows = json.loads(SCENES.read_text())
    if args.scene:
        rows = [row for row in rows if row["scene"] == args.scene]
        if len(rows) != 1:
            parser.error("Unknown scene ID")
    elif len(rows) != 150 or len({row["scene"] for row in rows}) != 150:
        parser.error("Expected 150 distinct scenes")
    layers, mano_root = mano_layers(config)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {name: profile(config, slam) for name, slam in [("hands", False), ("slam", True)]}
    record = args.output / "protocol.json"
    if record.exists():
        if json.loads(record.read_text()) != protocol:
            parser.error("Configuration changed. Use a new output directory.")
    elif args.stage == "predict":
        record.write_text(json.dumps(protocol, indent=2) + "\n")
    else:
        parser.error("Missing prediction protocol. Run predict first.")
    groups = {}
    if args.stage == "score":
        from metrics.evaluator import Metrics
        from metrics.utils import MetricKernel, _CameraMano
        from utils.mano import ManoModel

        kernel = MetricKernel(mano_layers=_CameraMano(ManoModel(str(mano_root))))
    for i, row in enumerate(rows, 1):
        print(f"{i}/{len(rows)} {row['scene']}", flush=True)
        root = args.output / row["scene"]
        if args.stage == "predict" and all(
            (root / name).is_file() for name in ("hands.npz", "trajectory.npz")
        ):
            continue
        seq = sequence(row, args.manifests, args.storage)
        if args.stage == "predict":
            predict(seq, config, root, layers)
            continue
        with np.load(root / "hands.npz") as hands, np.load(root / "trajectory.npz") as poses:
            samples = score_scene(kernel, dict(hands), dict(poses), ground_truth(seq, layers))
        group = "GenHumanEgo" if row["dataset"] == "genhumanego" else "EgoSuite"
        groups.setdefault(group, []).append(samples)
    if groups:
        report = {group: aggregate(samples, Metrics.summarize) for group, samples in groups.items()}
        path = args.output / args.scene if args.scene else args.output
        result = json.dumps(report, indent=2, allow_nan=False)
        (path / "summary.json").write_text(result + "\n")
        print(result)


if __name__ == "__main__":
    main()
