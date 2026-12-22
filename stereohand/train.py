"""StereoHand Mask and MANO training entry point."""

import argparse
from functools import partial
import json
import os
from pathlib import Path


def install(options):
    from infinihand.training import engine, initialization
    from .dataloader import build_stereo_loader
    from .losses import install_temporal
    from .model import StereoHand

    def validate_stereo_initialization(cfg, **kwargs):
        for key in ("pi3_checkpoint", "stereo_checkpoint", "frontend_checkpoint"):
            if not options.get(key) or not Path(options[key]).is_file():
                raise FileNotFoundError(options.get(key, key))
        if (
            cfg.resume_checkpoint
            or cfg.finetune_checkpoint
            or kwargs.get("resume_checkpoint")
            or kwargs.get("finetune_checkpoint")
        ):
            raise ValueError("StereoHand exact resume has not been validated")

    engine.LingBotMapHand = StereoHand
    initialization.validate_initialization = validate_stereo_initialization
    engine.build_loader = partial(
        build_stereo_loader, options=options, build_base_loader=engine.build_loader
    )
    if options.get("random_num_views"):
        from .sampling import synchronized_fetch

        engine.fetch_hand_batch_with_retry = synchronized_fetch
    for name in ("PROBABILITY_MASK_ONLY_ROOTS", "DETECTION_ONLY_ROOTS", "MANO_ONLY_ROOTS"):
        setattr(engine, name, (*getattr(engine, name), "stereo_fusion"))
    install_temporal(engine, options)
    return engine


def validate_training_files(cfg, options):
    """Check local paths without constructing a model or reading dataset storage."""
    for key in ("pi3_repo", "stereo_repo"):
        if not Path(options[key]).is_dir():
            raise FileNotFoundError(f"{key}: {options[key]}")
    for key in (
        "pi3_checkpoint",
        "stereo_checkpoint",
        "frontend_checkpoint",
        "storage_config",
        "temporal_initial_model",
        "temporal_initial_checkpoint",
    ):
        value = options.get(key)
        required = key in (
            "pi3_checkpoint",
            "stereo_checkpoint",
            "frontend_checkpoint",
            "storage_config",
        )
        if (required or value) and not (value and Path(value).is_file()):
            raise FileNotFoundError(f"{key}: {value}")
    if options.get("temporal_initial_checkpoint") and not options.get("temporal_initial_model"):
        raise ValueError("temporal_initial_checkpoint requires its matching temporal_initial_model")
    from .dataloader import TRAIN_DATASETS

    if not cfg.dataset_jsons:
        raise ValueError("Provide EgoPro or EgoStandard training manifests")
    for manifest in cfg.dataset_jsons:
        data = json.loads(Path(manifest).read_text())
        if data.get("dataset_name") not in TRAIN_DATASETS:
            raise ValueError(f"Expected EgoPro or EgoStandard training data: {manifest}")
        if not data.get("scenes"):
            raise ValueError(f"No completed stereo scenes: {manifest}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train StereoHand Mask or MANO from prepared stereo manifests"
    )
    parser.add_argument("--config", required=True, help="Trainer YAML for one branch")
    parser.add_argument("--stereo-config", required=True, help="Companion stereo/backbone JSON")
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Check configs and local paths without initializing CUDA",
    )
    args = parser.parse_args(argv)
    stereo_config = Path(args.stereo_config).resolve()
    options = json.loads(stereo_config.read_text())
    os.environ["STEREOHAND_CONFIG"] = str(stereo_config)
    storage_config = os.environ.setdefault("STEREOHAND_STORAGE_CONFIG", options["storage_config"])
    options["storage_config"] = storage_config
    engine = install(options)
    cfg = engine.load_config(args.config)
    if (
        cfg.train_camera_head_only
        or cfg.train_camera_scale_head_only
        or cfg.abs_pose_loss_weight
        or cfg.rel_pose_loss_weight
        or cfg.world_joints_loss_weight
        or cfg.world_mano_loss_weight
    ):
        raise ValueError("StereoHand hand training uses left-camera supervision")
    if cfg.step_memory_enabled:
        raise ValueError("Pi3 multi-view interaction is not LingBot streaming memory")
    if (
        cfg.finetune_checkpoint
        or cfg.resume_checkpoint
        or os.environ.get("FINETUNE_CHECKPOINT", "").strip()
        or os.environ.get("RESUME_CHECKPOINT", "").strip()
    ):
        raise ValueError(
            "Use frontend or temporal initialization. Exact StereoHand resume is not validated."
        )
    validate_training_files(cfg, options)
    if args.check_config:
        print(
            json.dumps(
                dict(
                    status="config_paths_valid",
                    frames=cfg.num_views,
                    batch_size=cfg.batch_size,
                    global_batch_size=cfg.global_batch_size,
                    train_steps=cfg.train_steps,
                    coordinate="left camera",
                    stage="mano" if cfg.train_mano_modules_only else "mask",
                )
            )
        )
        return
    engine.main(["--config", args.config])


if __name__ == "__main__":
    main()
