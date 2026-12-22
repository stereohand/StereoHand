"""StereoHand inference: calibrated stereo input, MANO, rig BA and export."""

import argparse
import json
import os
from pathlib import Path


def load_config(path):
    path = Path(path).resolve()
    value = json.loads(os.path.expandvars(path.read_text()))
    path_keys = {
        "hand_config",
        "backbone_config",
        "runtime_deps",
        "mask_initial",
        "mask_checkpoint",
        "mano_initial",
        "mano_checkpoint",
        "matching_checkpoint",
        "inference_cache",
        "dinov2_repo",
        "salad_checkpoint",
        "motion_cache",
        "manifest",
        "storage_config",
        "pi3_repo",
        "pi3_checkpoint",
        "stereo_repo",
        "stereo_checkpoint",
        "lingbotmap_root",
        "wilor_root",
        "wilor_cfg",
        "wilor_ckpt",
        "mano_model_path",
    }

    def resolve(obj):
        if isinstance(obj, dict):
            for key, v in obj.items():
                if key in path_keys and isinstance(v, str) and v:
                    q = Path(v).expanduser()
                    obj[key] = str(q if q.is_absolute() else path.parent / q)
                else:
                    resolve(v)

    resolve(value)
    return value


def make_sequence(spec):
    from .sequence import LocalSequence, PreparedSequence

    kind = spec.get("adapter", "local")
    if kind == "local":
        return LocalSequence(spec["manifest"])
    if kind == "prepared":
        return PreparedSequence(
            spec["manifest"],
            spec["dataset"],
            spec["scene"],
            spec["storage_config"],
            spec["mano_left_basis"],
        )
    raise ValueError(f"Unknown sequence adapter {kind}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="StereoHand: reconstruct hands and camera motion from stereo video"
    )
    parser.add_argument("--config", required=True, help="JSON model and sequence configuration")
    parser.add_argument(
        "--sequence", help="Override the configured input with a local stereo sequence JSON"
    )
    parser.add_argument(
        "--output", help="New output directory (required when running reconstruction)"
    )
    parser.add_argument(
        "--render", action="store_true", help="Render calibrated left/right overlays"
    )
    parser.add_argument(
        "--check-sequence",
        action="store_true",
        help="Check timestamps, calibration and the first stereo pair; do not load weights",
    )
    args = parser.parse_args(argv)
    if not args.check_sequence and not args.output:
        parser.error("--output is required unless --check-sequence is set")
    config = load_config(args.config)
    sequence_spec = (
        {"adapter": "local", "manifest": str(Path(args.sequence).expanduser().resolve())}
        if args.sequence
        else config["sequence"]
    )
    seq = make_sequence(sequence_spec)
    if args.check_sequence:
        batch = seq.batch([0])
        image_hw = list(batch["images"].shape[-2:])
        model = config.get("model", {})
        if not model.get("hand_config") or "hand" in model:
            hand = model.get("hand", {})
            expected = [hand.get("image_height", 378), hand.get("image_width", 518)]
            if image_hw != expected:
                parser.error(
                    f"first stereo pair is {image_hw}; expected {expected} (height, width)"
                )
        print(
            json.dumps(
                dict(
                    status="sequence_metadata_and_first_pair_valid",
                    frames=len(seq),
                    image_hw=image_hw,
                    adapter=sequence_spec.get("adapter", "local"),
                )
            )
        )
        return
    from .reconstruction import reconstruct

    config["sequence"] = sequence_spec
    reconstruct(seq, config, args.output)
    if args.render:
        from .visualization import render

        render(seq, args.output)


if __name__ == "__main__":
    main()
