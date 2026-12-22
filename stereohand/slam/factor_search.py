"""Configurable factor search using MASt3R-SLAM's CUDA refinement kernel.

Only factor builders use this dispatcher. The generic fast_matching.search
continues to provide arbitrary radii and the second-best gap for other callers.
Targets must already be normalized float32 descriptors from fast_matching.prepare.
"""

from functools import lru_cache
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import torch
import torch.nn.functional as F

from .matching import sample
from .fast_matching import search as reference_search

DEFAULT_BACKEND = "mast3r_fp16"
BACKENDS = ("mast3r_fp16", "mast3r_fp32", "triton", "torch")
SCHEDULES = ((12, 1), (8, 1), (4, 1), (8, 2), (4, 2), (3, 1), (2, 1), (1, 1), (0, 1))
_schedule = ContextVar("stereohand_matching_schedule", default=None)


@contextmanager
def schedule(radius=12, dilation=1):
    """Scope a reconstruction's search without changing projection prefilters.

    The legacy geometric admission margin remains +/-12 pixels. The selected
    schedule only controls descriptor refinement, including retrieval factors.
    Nested runs and exceptions restore the caller's schedule.
    """
    if type(radius) is not int or type(dilation) is not int or (radius, dilation) not in SCHEDULES:
        raise ValueError(f"Unsupported matching radius/dilation: {radius}/{dilation}")
    token = _schedule.set((radius, dilation))
    try:
        yield
    finally:
        _schedule.reset(token)


def validate_backend(backend):
    if backend not in BACKENDS:
        raise ValueError(f"Unknown matching_backend {backend!r}; expected one of {BACKENDS}")
    return backend


@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load

    return load(
        name="stereohand_mast3r_schedule_v2",
        sources=[str(Path(__file__).parent / "csrc" / "mast3r_refine.cu")],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


def warmup(backend=DEFAULT_BACKEND):
    """Build outside reconstruction timing; compiler errors are explicit."""
    validate_backend(backend)
    if backend.startswith("mast3r_"):
        extension()


@torch.no_grad()
def search(source, target_normalized, uv, pred, radius=12, backend=DEFAULT_BACKEND):
    """Return (float32 xy, float32 cosine, None) for the CUDA factor backend.

    FP16 selects coordinates with sequential half-precision accumulation. The
    acceptance score is recomputed from the original float32 descriptors. This
    preserves threshold units, but does not make selected matches bitwise equal
    to Triton. Thresholding and reverse-cycle checks belong to the factor caller.
    """
    validate_backend(backend)
    radius, dilation = _schedule.get() or (radius, 1)
    if backend in ("triton", "torch"):
        if dilation != 1:
            raise ValueError("Coarse-to-fine dilation requires a mast3r CUDA backend")
        return reference_search(source, target_normalized, uv, pred, radius, backend)
    if (radius, dilation) not in SCHEDULES:
        raise ValueError("Unsupported MASt3R factor search schedule")
    if not all(t.is_cuda for t in (source, target_normalized, uv, pred)):
        raise ValueError('MASt3R factor search requires CUDA tensors; use backend="torch" on CPU')
    if any(t.device != source.device for t in (target_normalized, uv, pred)):
        raise ValueError("All search inputs must share a CUDA device")
    if (
        source.ndim != 3
        or target_normalized.ndim != 3
        or source.shape[-1] != target_normalized.shape[-1]
    ):
        raise ValueError("Descriptors must have shapes [H,W,C] with equal channel counts")
    if uv.ndim != 2 or uv.shape[1] != 2 or pred.shape != uv.shape:
        raise ValueError("Query and predicted coordinates must have shape [N,2]")
    if (
        target_normalized.dtype != torch.float32
        or uv.dtype != torch.float32
        or pred.dtype != torch.float32
    ):
        raise ValueError("Normalized targets and coordinates must be float32")
    if min(*source.shape, *target_normalized.shape) <= 0:
        raise ValueError("Descriptor dimensions must be nonempty")
    if not len(uv):
        return uv.clone(), uv.new_empty(0), None

    # Keep the exact source interpolation and center rounding of the baseline.
    query = F.normalize(sample(source, uv), dim=-1).contiguous()
    centers = (
        torch.nan_to_num(pred, nan=-100000.0, posinf=-100000.0, neginf=-100000.0)
        .round()
        .long()
        .contiguous()
    )
    half = backend == "mast3r_fp16"
    dtype, block = (torch.float16, 128) if half else (torch.float32, 16)
    target = target_normalized.to(dtype)[None].contiguous()
    queries = query.to(dtype)[None].contiguous()
    xy = extension().refine_matches(target, queries, centers[None], radius, dilation, block)[0][0]
    h, w, _ = target_normalized.shape
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    features = target_normalized[xy[:, 1].clamp(0, h - 1), xy[:, 0].clamp(0, w - 1)]
    score = (features.float() * query).sum(-1).masked_fill(~inside, -torch.inf)
    return xy.float(), score, None
