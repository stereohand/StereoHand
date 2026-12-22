"""Version-bound local inference snapshot, built by the strict reference loader.

The cache is a trusted local torch module artifact, like the upstream FFS asset.
It preserves buffers and module configuration as well as learned parameters.
It is not a portable training checkpoint and never bypasses a stale-cache error.
"""

import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time
import types

import torch

VERSION = 1
COMPONENTS = ("pi3", "stereo", "mask", "mano", "correspond_decoder", "correspond_head")


def _configs(config):
    if "hand" in config:
        hand = dict(config["hand"])
    else:
        import yaml

        hand = yaml.safe_load(Path(config["hand_config"]).read_text())
    options = (
        dict(config["backbones"])
        if "backbones" in config
        else json.loads(Path(config["backbone_config"]).read_text())
    )
    return hand, options


def _signature(path):
    p = Path(path).resolve()
    s = p.stat()
    return {"path": str(p), "size": s.st_size, "mtime_ns": s.st_mtime_ns, "ctime_ns": s.st_ctime_ns}


def _versions():
    versions = {"python": platform.python_version()}
    for package in ("torch", "torchvision", "numpy", "timm", "smplx", "safetensors", "einops"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def binding(config):
    """Cheap file identity checks replace re-reading gigabytes on every start."""
    # Restored modules receive these runtime-only options after loading. They
    # neither select weights nor change the model tensors stored in the cache.
    config = {
        k: v for k, v in config.items() if k not in ("inference_cache", "tracking_acceleration")
    }
    hand, options = _configs(config)
    paths = [
        config[k]
        for k in (
            "hand_config",
            "backbone_config",
            "mask_initial",
            "mask_checkpoint",
            "mano_initial",
            "mano_checkpoint",
            "matching_checkpoint",
        )
        if config.get(k)
    ]
    paths += [hand[k] for k in ("wilor_cfg", "wilor_ckpt") if hand.get(k)]
    paths += [options[k] for k in ("pi3_checkpoint", "stereo_checkpoint") if options.get(k)]
    mano = Path(hand.get("mano_model_path") or str(Path(hand["wilor_root"]) / "mano_data"))
    paths += [str(p) for p in sorted(mano.glob("*")) if p.suffix in (".pkl", ".npz")]
    return {
        "config": config,
        "assets": [_signature(p) for p in sorted(set(paths))],
        "versions": _versions(),
    }


def _prepare_imports(config):
    hand, options = _configs(config)
    # Same source precedence as the reference constructors, without loading weights.
    for path in (
        config.get("runtime_deps"),
        hand.get("lingbotmap_root"),
        hand.get("wilor_root"),
        options.get("pi3_repo"),
        options.get("stereo_repo"),
    ):
        if path:
            sys.path.insert(0, str(Path(path).resolve()))
    from stereohand.compat import legacy_mano_assets
    from infinihand.models.lingbotmap_hand_v6 import _install_wilor_import_shims

    legacy_mano_assets()
    _install_wilor_import_shims()
    # FFS installs historical foundation_stereo_ori aliases during this import;
    # its serialized objects and source manifest can refer to those aliases.
    importlib.import_module("core.foundation_stereo")
    name = "lingbotmap_hand_mano_wrapper"
    path = Path(hand["wilor_root"]) / "wilor/models/mano_wrapper.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


def _source_manifest(config):
    hand, options = _configs(config)
    import infinihand
    import stereohand

    roots = [Path(stereohand.__file__).resolve().parent, Path(infinihand.__file__).resolve().parent]
    roots += [
        Path(p).resolve()
        for p in (
            hand.get("lingbotmap_root"),
            hand.get("wilor_root"),
            options.get("pi3_repo"),
            options.get("stereo_repo"),
        )
        if p
    ]
    sources = {}
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if not path or not str(path).endswith(".py"):
            continue
        p = Path(path).resolve()
        if p.is_file() and any(p.is_relative_to(root) for root in roots):
            sources[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return sources


def fingerprint(model):
    """Audit all parameters and buffers, including non-persistent image statistics."""
    result = {}
    for component in COMPONENTS:
        module = getattr(model, component)
        values = list(module.named_parameters()) + list(module.named_buffers())
        for name, value in values:
            v = value.detach().cpu().contiguous()
            result[component + "." + name] = {
                "shape": list(v.shape),
                "dtype": str(v.dtype),
                "digest": hashlib.sha256(
                    v.reshape(-1).view(torch.uint8).numpy().tobytes()
                ).hexdigest(),
            }
    v = model.matching_token.detach().cpu().contiguous()
    result["matching_token"] = {
        "shape": list(v.shape),
        "dtype": str(v.dtype),
        "digest": hashlib.sha256(v.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest(),
    }
    return result


def export(model, config, output):
    """Save a fresh, strictly loaded model. Moves the supplied model to CPU."""
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    before = binding(config)
    started = time.perf_counter()
    for name in COMPONENTS:
        getattr(model, name).cpu().eval().requires_grad_(False)
    # The upstream MANO wrapper is loaded with importlib under this module name.
    # Register the exact class already used by the reference (including deepcopy).
    wrapper = types.ModuleType("lingbotmap_hand_mano_wrapper")
    wrapper.__file__ = str(Path(model.mano.cfg.wilor_root) / "wilor/models/mano_wrapper.py")
    wrapper.MANO = type(model.mano.mano_right)
    sys.modules[wrapper.__name__] = wrapper
    payload = {
        "version": VERSION,
        "components": {n: getattr(model, n) for n in COMPONENTS},
        "matching_token": model.matching_token.cpu(),
        "provenance": dict(model.provenance),
    }
    temporary = root / "modules.pt.incomplete"
    torch.save(payload, temporary)
    with temporary.open("rb") as f:
        os.fsync(f.fileno())
    if before != binding(config):
        raise RuntimeError("Source assets changed during cache export; rebuild in a new directory")
    temporary.rename(root / "modules.pt")
    manifest = {
        "version": VERSION,
        "binding": before,
        "sources": _source_manifest(config),
        "tensor_fingerprints": fingerprint(model),
        "module_bytes": (root / "modules.pt").stat().st_size,
        "reference_startup": model.startup_timings,
        "export_seconds": time.perf_counter() - started,
    }
    (root / "manifest.json.incomplete").write_text(json.dumps(manifest, indent=2))
    (root / "manifest.json.incomplete").rename(root / "manifest.json")
    return manifest


def restore(target, config, device):
    root = Path(config["inference_cache"]).resolve()
    begin = time.perf_counter()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("version") != VERSION:
        raise ValueError("Unsupported inference cache version; rebuild the cache")
    if manifest["binding"] != binding(config):
        raise ValueError(
            "Inference cache config, source asset or runtime version changed; rebuild the cache"
        )
    if (root / "modules.pt").stat().st_size != manifest["module_bytes"]:
        raise ValueError("Incomplete inference cache; rebuild the cache")
    _prepare_imports(config)
    for name, expected in manifest["sources"].items():
        module = importlib.import_module(name)
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Inference cache source changed: {name}; rebuild the cache")
    target.startup_timings["manifest_and_imports"] = time.perf_counter() - begin
    begin = time.perf_counter()
    # mmap avoids a second full CPU allocation. Loading directly to the target
    # device preserves serialized shared storages and skips module constructors.
    payload = torch.load(root / "modules.pt", map_location=device, mmap=True, weights_only=False)
    if payload.get("version") != VERSION or set(payload["components"]) != set(COMPONENTS):
        raise ValueError("Invalid inference cache payload")
    for name in COMPONENTS:
        setattr(target, name, payload["components"][name])
        getattr(target, name).eval().requires_grad_(False)
    target.matching_token = payload["matching_token"]
    target.provenance = payload["provenance"]
    target.device = device
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    target.startup_timings.update(restore_and_transfer=time.perf_counter() - begin, backend="cache")
    print("[shared-heads] Ready: verified local inference cache", flush=True)
