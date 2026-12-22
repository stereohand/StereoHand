"""Resolve portable temporal-training templates into a fresh run directory."""

import argparse
import json
from pathlib import Path
from string import Template
import yaml


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument(
        "--data", type=Path, required=True, help="Directory containing egopro.json and egostandard.json"
    )
    p.add_argument(
        "--storage-config",
        type=Path,
        required=True,
        help="Local object-storage configuration; never copied",
    )
    p.add_argument("--output", type=Path, required=True, help="New configuration and run root")
    p.add_argument("--global-batch-size", type=int, default=32)
    p.add_argument("--batch-size-per-gpu", type=int, default=1)
    a = p.parse_args(argv)
    if a.global_batch_size < 1:
        p.error("--global-batch-size must be positive")
    if a.batch_size_per_gpu < 1 or a.global_batch_size % a.batch_size_per_gpu:
        p.error("--batch-size-per-gpu must be positive and divide --global-batch-size")
    root = Path(__file__).resolve().parents[1]
    out = a.output.resolve()
    values = dict(
        STEREOHAND_ASSETS=str(a.assets.resolve()),
        STEREOHAND_DATA=str(a.data.resolve()),
        STEREOHAND_STORAGE_CONFIG=str(a.storage_config.resolve()),
        STEREOHAND_ROOT=str(root),
        STEREOHAND_RUN=str(out),
    )

    def resolve(value):
        if isinstance(value, str):
            return Template(value).substitute(values)
        if isinstance(value, list):
            return [resolve(v) for v in value]
        if isinstance(value, dict):
            return {k: resolve(v) for k, v in value.items()}
        return value

    configs = {}
    for stage in ("mask", "mano"):
        yaml_path = root / "configs/temporal" / f"pi3_{stage}.yaml"
        cfg = resolve(yaml.safe_load(yaml_path.read_text()))
        cfg["batch_size"] = a.batch_size_per_gpu
        cfg["global_batch_size"] = a.global_batch_size
        options = resolve(json.loads(yaml_path.with_suffix(".json").read_text()))
        configs[stage] = (cfg, options)
    out.mkdir(parents=True, exist_ok=False)
    for stage, (cfg, options) in configs.items():
        (out / f"{stage}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        (out / f"{stage}.json").write_text(json.dumps(options, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                output=str(out),
                stages=list(configs),
                global_batch_size=a.global_batch_size,
                batch_size_per_gpu=a.batch_size_per_gpu,
                world_size=a.global_batch_size // a.batch_size_per_gpu,
            )
        )
    )


if __name__ == "__main__":
    main()
