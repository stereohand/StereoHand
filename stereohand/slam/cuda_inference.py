"""Opt-in, inference-only accelerators. No upstream installation is modified."""

import time
import types
import torch
from torch.nn import functional as F
import triton
import triton.language as tl


@triton.jit
def _rope(
    X,
    P,
    C,
    S,
    Y,
    N: tl.constexpr,
    H: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    XS0: tl.constexpr,
    XS1: tl.constexpr,
    XS2: tl.constexpr,
    XS3: tl.constexpr,
    PS0: tl.constexpr,
    PS1: tl.constexpr,
    PS2: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    q = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = q % D
    t = q // D % T
    h = q // (D * T) % H
    b = q // (D * T * H)
    half: tl.constexpr = D // 2
    quarter: tl.constexpr = D // 4
    axis = d // half
    within = d % half
    other = axis * half + (within + quarter) % half
    pos = tl.load(P + b * PS0 + t * PS1 + axis * PS2, q < N, 0)
    valid = (q < N) & (pos >= 0) & (pos < CAP)
    x = tl.load(X + b * XS0 + h * XS1 + t * XS2 + d * XS3, q < N, 0)
    r = tl.load(X + b * XS0 + h * XS1 + t * XS2 + other * XS3, q < N, 0).to(tl.float32)
    r = tl.where(within < quarter, -r, r)
    c = tl.load(C + pos * half + within, valid, 0).to(tl.float32)
    s = tl.load(S + pos * half + within, valid, 0).to(tl.float32)
    # Eager BF16/FP16 rounds BOTH products before adding. Preserve those rounds.
    a = (x.to(tl.float32) * c).to(Y.dtype.element_ty).to(tl.float32)
    z = (r * s).to(Y.dtype.element_ty).to(tl.float32)
    tl.store(Y + q, tl.where(valid, a + z, float("nan")), q < N)


class RopeForward:
    def __init__(self, module):
        self.module = module
        self.original = module.forward
        self.capacity = None
        self.calls = 0

    def __call__(self, tokens, positions):
        if (
            self.capacity is None
            or not tokens.is_cuda
            or torch.is_grad_enabled()
            or tokens.shape[-1] % 4
        ):
            return self.original(tokens, positions)
        b, h, t, d = tokens.shape
        if positions.shape != (b, t, 2):
            raise ValueError("RoPE position shape mismatch")
        cos, sin = self.module.get_cos_sin(d // 2, self.capacity, tokens.device, tokens.dtype)
        output = torch.empty(tokens.shape, device=tokens.device, dtype=tokens.dtype)
        _rope[(triton.cdiv(tokens.numel(), 512),)](
            tokens,
            positions,
            cos,
            sin,
            output,
            tokens.numel(),
            h,
            t,
            d,
            *tokens.stride(),
            *positions.stride(),
            self.capacity,
            512,
            enable_fp_fusion=False,
        )
        self.calls += 1
        return output


def _tree_map(fn, value):
    if torch.is_tensor(value):
        return fn(value)
    if isinstance(value, tuple):
        return tuple(_tree_map(fn, x) for x in value)
    if isinstance(value, list):
        return [_tree_map(fn, x) for x in value]
    if isinstance(value, dict):
        return {k: _tree_map(fn, v) for k, v in value.items()}
    return value


class GraphForward:
    """Bounded shape buckets with independent outputs and explicit capture cost.

    Arguments must be positional tensors; keyword arguments must be scalars.
    Frozen model parameters, CUDA device, and inference-only use are required.
    Reconfigure after changing weights. No input/weight changes are inferred.
    """

    def __init__(self, original, max_buckets=4):
        self.original = original
        self.max_buckets = max_buckets
        self.buckets = {}
        self.replays = 0
        self.fallbacks = 0
        self.capture_seconds = 0.0

    def __call__(self, *args, **kwargs):
        if (
            torch.is_grad_enabled()
            or not args
            or not all(torch.is_tensor(x) and x.is_cuda for x in args)
        ):
            self.fallbacks += 1
            return self.original(*args, **kwargs)
        key = (
            tuple((tuple(x.shape), x.dtype, x.device) for x in args),
            tuple(sorted(kwargs.items())),
            torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"),
        )
        if key not in self.buckets:
            if len(self.buckets) >= self.max_buckets:
                self.fallbacks += 1
                return self.original(*args, **kwargs)
            started = time.perf_counter()
            inputs = tuple(x.detach().clone().contiguous() for x in args)
            stream = torch.cuda.Stream(device=args[0].device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    output = self.original(*inputs, **kwargs)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize(args[0].device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = self.original(*inputs, **kwargs)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize(args[0].device)
            self.buckets[key] = (graph, inputs, output)
            self.capture_seconds += time.perf_counter() - started
        graph, inputs, output = self.buckets[key]
        for dst, src in zip(inputs, args):
            dst.copy_(src)
        graph.replay()
        self.replays += 1
        # Graph-owned outputs cannot escape: the next replay overwrites them.
        return _tree_map(lambda x: x.clone(), output)

    def stats(self):
        return dict(
            buckets=len(self.buckets),
            replays=self.replays,
            fallbacks=self.fallbacks,
            capture_seconds=self.capture_seconds,
        )


class StereoGraphRun:
    """One FFS graph for both directions; resize geometry only when consumed."""

    def __init__(self, stereo):
        self.stereo = stereo
        self.settings = (stereo.iters, stereo.model.args.max_disp)
        self.graph = GraphForward(self.core, max_buckets=1)

    def core(self, left, right):
        h, w = left.shape[-2:]
        ph = (-h) % 32
        pw = (-w) % 32
        held = {}
        hook = self.stereo.model.update_block.register_forward_hook(
            lambda m, a, o: held.__setitem__(
                "geo", (o[0][0] if isinstance(o[0], (list, tuple)) else o[0]).detach()
            )
        )
        try:
            with torch.autocast("cuda", dtype=torch.float16):
                disparity = self.stereo.model(
                    F.pad(left * 255, (0, pw, 0, ph)),
                    F.pad(right * 255, (0, pw, 0, ph)),
                    iters=self.stereo.iters,
                    test_mode=True,
                    optimize_build_volume="pytorch1",
                )
        finally:
            hook.remove()
        return disparity, held["geo"]

    def __call__(self, left, right, return_geometry=True):
        if self.settings != (self.stereo.iters, self.stereo.model.args.max_disp):
            raise RuntimeError("FFS graph settings changed; reconfigure tracking acceleration")
        h, w = left.shape[-2:]
        ph = (-h) % 32
        pw = (-w) % 32
        d, g = self.graph(left, right)
        if not return_geometry:
            return d.float()[..., :h, :w], None
        g = F.interpolate(g.float(), size=(h + ph, w + pw), mode="bilinear", align_corners=False)[
            ..., :h, :w
        ]
        return d.float()[..., :h, :w], g

    def stats(self):
        return self.graph.stats()


class InferenceAcceleration:
    def __init__(self, model, options):
        self.restores = []
        self.ropes = []
        self.graphs = {}
        if options.get("cuda_rope", False):
            seen = set()
            for root in (model.pi3, model.correspond_decoder):
                for module in root.modules():
                    if (
                        id(module) not in seen
                        and type(module).__name__ == "RoPE2D"
                        and hasattr(module, "get_cos_sin")
                    ):
                        seen.add(id(module))
                        wrapper = RopeForward(module)
                        self.replace(module, "forward", wrapper)
                        self.ropes.append(wrapper)
            if not self.ropes:
                raise RuntimeError("No compatible Pi3 RoPE2D found")
        if options.get("ffs_cuda_graph", False):
            # Upstream creates mean/std from Python lists each forward; that
            # synchronous H2D copy is forbidden during capture. Cache identical
            # constants in a private copy of this instance's forward globals.
            normalize_cache = {}

            def normalize_image(img):
                key = (img.device, img.dtype)
                if key not in normalize_cache:
                    normalize_cache[key] = (
                        img.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
                        img.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
                    )
                mean, std = normalize_cache[key]
                return (img / 255.0 - mean) / std

            fn = model.stereo.model.forward.__func__
            scope = dict(fn.__globals__, normalize_image=normalize_image)
            private = types.FunctionType(
                fn.__code__, scope, fn.__name__, fn.__defaults__, fn.__closure__
            )
            private.__kwdefaults__ = fn.__kwdefaults__
            self.replace(
                model.stereo.model, "forward", types.MethodType(private, model.stereo.model)
            )
            for module in model.stereo.model.modules():
                if type(module).__name__ == "PositionalEncodingFourier":
                    # EdgeNeXt's shape-only encoding allocates a CPU zero mask.
                    # Weights are frozen, so keep its exact warmed CUDA output.
                    self.replace(module, "forward", ShapeEncoding(module))
            if "stereo_forward_iters" in options or "stereo_reverse_iters" in options:
                from functools import partial
                from .ffs_iterations import IterationGraphRun, stereo_forward, validate_iterations

                forward = options.get("stereo_forward_iters", model.stereo.iters)
                reverse = options.get("stereo_reverse_iters", model.stereo.iters)
                validate_iterations(forward, reverse)
                self.graphs["ffs"] = IterationGraphRun(model.stereo)
                self.replace(model.stereo, "_run", self.graphs["ffs"])
                self.replace(
                    model.stereo,
                    "forward",
                    partial(
                        stereo_forward, model.stereo, forward_iters=forward, reverse_iters=reverse
                    ),
                )
            else:
                self.graphs["ffs"] = StereoGraphRun(model.stereo)
                self.replace(model.stereo, "_run", self.graphs["ffs"])

    def replace(self, obj, name, value):
        self.restores.append((obj, name, name in obj.__dict__, getattr(obj, name)))
        setattr(obj, name, value)

    def set_image_hw(self, h, w):
        # Pi3 PositionGetter creates [0,h/14) x [0,w/14), then adds one;
        # register tokens use position zero. Heads reuse those positions.
        for rope in self.ropes:
            rope.capacity = max(h // 14, w // 14) + 1

    def close(self):
        for obj, name, owned, value in reversed(self.restores):
            if owned:
                setattr(obj, name, value)
            else:
                delattr(obj, name)
        self.restores.clear()
        for runner in self.graphs.values():
            runner.graph.buckets.clear()
        self.graphs.clear()
        self.ropes.clear()

    def stats(self):
        return dict(
            rope_modules=len(self.ropes),
            rope_calls=sum(r.calls for r in self.ropes),
            graphs={k: g.stats() for k, g in self.graphs.items()},
        )


class ShapeEncoding:
    def __init__(self, module):
        self.module = module
        self.original = module.forward
        self.cache = {}

    def __call__(self, shape):
        weight = self.module.token_projection.weight
        key = (
            tuple(shape),
            weight.device,
            weight.dtype,
            weight._version,
            torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"),
        )
        if key not in self.cache:
            if len(self.cache) >= 4:
                raise RuntimeError("Unexpected FFS positional encoding shape")
            self.cache[key] = self.original(shape).detach()
        return self.cache[key]
