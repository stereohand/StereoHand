"""Prepare full-branch files for the existing StereoHand inference loader."""

import argparse
import json
from pathlib import Path
from zipfile import is_zipfile

from .infer import load_config


BRANCHES = ("mask", "mano", "matching")


def unpack(checkpoint, config_path, output):
    """Unpack a trusted stereohand-joint-v1 file without changing tensor values."""
    import torch

    checkpoint = Path(checkpoint).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not is_zipfile(checkpoint):
        raise ValueError(f"Invalid or incomplete checkpoint archive: {checkpoint}")
    bundle = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(bundle, dict) or bundle.get("format") != "stereohand-joint-v1":
        raise ValueError("Expected a stereohand-joint-v1 checkpoint")
    states = bundle.get("states")
    if not isinstance(states, dict) or any(
        not isinstance(states.get(name), dict) or not states[name] for name in BRANCHES
    ):
        raise ValueError("Checkpoint must contain complete mask, mano and matching states")

    steps = bundle.get("steps", {})
    branch_steps = {name: int(steps[name]["step"]) for name in ("mask", "mano")}
    # Resolve relative paths before moving the configuration to a new directory.
    config = load_config(config_path)
    model = config["model"]
    root = Path(output).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    model.pop("inference_cache", None)
    for name in BRANCHES:
        target = root / f"{name}.pt"
        torch.save({"model": states[name]}, target)
        model[f"{name}_checkpoint"] = str(target)
        if name in branch_steps:
            model[f"{name}_initial"] = str(target)
            model[f"{name}_step"] = branch_steps[name]
    target_config = root / "reconstruct.json"
    target_config.write_text(json.dumps(config, indent=2) + "\n")
    return target_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Trusted joint checkpoint file")
    parser.add_argument("--config", required=True, help="Base reconstruction JSON")
    parser.add_argument("--output", required=True, help="New output directory")
    args = parser.parse_args(argv)
    print(unpack(args.checkpoint, args.config, args.output))


if __name__ == "__main__":
    main()
