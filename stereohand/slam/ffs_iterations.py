"""Instance-local FFS forward/reverse schedules with bounded CUDA graph storage."""

from collections import Counter
from functools import partial

import torch
from torch.nn import functional as F

from stereohand.geometry import pixel_grid, sample_pixels


def validate_iterations(forward, reverse):
    if type(forward) is not int or type(reverse) is not int or forward < 1 or reverse < 0:
        raise ValueError("Forward iterations must be positive; reverse may be zero")


@torch.no_grad()
def stereo_forward(stereo, left, right, valid_left, valid_right, *, forward_iters, reverse_iters):
    validate_iterations(forward_iters, reverse_iters)
    ds, gs, cs = [], [], []
    for a, b, vl, vr in zip(left, right, valid_left, valid_right):
        d, g = stereo._run(a[None], b[None], iters=forward_iters)
        if reverse_iters:
            dr, _ = stereo._run(
                b[None].flip(-1),
                a[None].flip(-1),
                return_geometry=not getattr(stereo, "skip_reverse_geometry", False),
                iters=reverse_iters,
            )
            dr = dr.flip(-1)
        h, w = d.shape[-2:]
        xy = pixel_grid(h, w, d.device)[None].clone()
        xy[..., 0] -= d[:, 0]
        bounds = (xy[..., 0] >= 0) & (xy[..., 0] <= w - 1)
        valid = (
            vl[None]
            & bounds[:, None]
            & (sample_pixels(vr[None].float(), xy, (h, w)) > 0.999)
            & torch.isfinite(d)
            & (d > 0.1)
        )
        if reverse_iters:
            diff = (d - sample_pixels(dr, xy, (h, w))).abs()
            valid = valid & (diff < 1)
            confidence = valid.float() * torch.exp(-diff.nan_to_num(nan=100))
        else:
            # Geometric eligibility only: no fabricated LR-consistency evidence.
            confidence = valid.float()
        ds.append(d)
        gs.append(g)
        cs.append(confidence)
    return torch.cat(ds), torch.cat(gs), torch.cat(cs)


class IterationGraphRun:
    """Share a graph for equal iteration counts; at most two graph buckets."""

    def __init__(self, stereo):
        from .cuda_inference import GraphForward

        self.stereo = stereo
        self.graph = GraphForward(self.core, max_buckets=2)
        self.calls = Counter()

    def core(self, left, right, *, iters):
        h, w = left.shape[-2:]
        ph, pw = (-h) % 32, (-w) % 32
        held = {}
        hook = self.stereo.model.update_block.register_forward_hook(
            lambda m, a, o: held.__setitem__(
                "geo", (o[0][0] if isinstance(o[0], (list, tuple)) else o[0]).detach()
            )
        )
        try:
            with torch.autocast("cuda", dtype=torch.float16):
                d = self.stereo.model(
                    F.pad(left * 255, (0, pw, 0, ph)),
                    F.pad(right * 255, (0, pw, 0, ph)),
                    iters=iters,
                    test_mode=True,
                    optimize_build_volume="pytorch1",
                )
        finally:
            hook.remove()
        return d, held["geo"]

    def __call__(self, left, right, return_geometry=True, *, iters):
        h, w = left.shape[-2:]
        ph, pw = (-h) % 32, (-w) % 32
        d, g = self.graph(left, right, iters=iters)
        self.calls[iters] += 1
        if not return_geometry:
            return d.float()[..., :h, :w], None
        g = F.interpolate(g.float(), size=(h + ph, w + pw), mode="bilinear", align_corners=False)[
            ..., :h, :w
        ]
        return d.float()[..., :h, :w], g

    def stats(self):
        return dict(self.graph.stats(), calls_by_iterations=dict(self.calls))


def configure(model, forward, reverse):
    """Clear stale stereo features and install an independently reversible adapter."""
    validate_iterations(forward, reverse)
    options = dict(model.tracking_acceleration)
    for key in ("stereo_forward_iters", "stereo_reverse_iters", "lr_consistency"):
        options.pop(key, None)
    if not options.get("ffs_cuda_graph"):
        raise ValueError("This controlled ablation requires the released FFS graph path")
    model.configure_tracking_acceleration(options)
    acceleration = model.cuda_acceleration
    runner = IterationGraphRun(model.stereo)
    acceleration.graphs["ffs"] = runner
    acceleration.replace(model.stereo, "_run", runner)
    acceleration.replace(
        model.stereo,
        "forward",
        partial(stereo_forward, model.stereo, forward_iters=forward, reverse_iters=reverse),
    )
    model.tracking_acceleration.update(
        stereo_forward_iters=forward, stereo_reverse_iters=reverse, lr_consistency=bool(reverse)
    )
    return runner
