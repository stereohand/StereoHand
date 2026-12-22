"""Geometry-guided candidate matcher. GT is never an input to this module.

Raw descriptors serve interpolated queries; normalized targets are cached once.
Fused Triton search preserves row-major tie order and FP32 cosine accumulation.
"""

import math
import torch
import torch.nn.functional as F
from .matching import sample

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:

    @triton.jit
    def _search(
        Q,
        D,
        P,
        UV,
        S,
        GAP,
        H: tl.constexpr,
        W: tl.constexpr,
        C: tl.constexpr,
        R: tl.constexpr,
        B: tl.constexpr,
        DC: tl.constexpr,
    ):
        i = tl.program_id(0)
        k = tl.arange(0, B)
        d = tl.arange(0, DC)
        # torch.round uses nearest even. P has already been rounded by torch.
        x = tl.load(P + i * 2).to(tl.int32) + k % (2 * R + 1) - R
        y = tl.load(P + i * 2 + 1).to(tl.int32) + k // (2 * R + 1) - R
        valid = (k < (2 * R + 1) ** 2) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
        f = tl.load(
            D + (y[:, None] * W + x[:, None]) * C + d[None, :], valid[:, None] & (d[None, :] < C), 0
        )
        q = tl.load(Q + i * C + d, d < C, 0)
        score = tl.sum(f * q[None, :], 1)
        score = tl.where(valid, score, -float("inf"))
        best = tl.max(score, 0)
        idx = tl.min(tl.where(score == best, k, 2147483647), 0)
        separate = (tl.abs(k % (2 * R + 1) - idx % (2 * R + 1)) > 2) | (
            tl.abs(k // (2 * R + 1) - idx // (2 * R + 1)) > 2
        )
        second = tl.max(tl.where(separate, score, -float("inf")), 0)
        tl.store(UV + i * 2, tl.load(P + i * 2) + idx % (2 * R + 1) - R)
        tl.store(UV + i * 2 + 1, tl.load(P + i * 2 + 1) + idx // (2 * R + 1) - R)
        tl.store(S + i, best)
        tl.store(GAP + i, best - second)


def prepare(desc):
    return F.normalize(desc.float(), dim=-1).contiguous()


def search(source, target_normalized, uv, pred, radius=12, backend="triton"):
    n = len(uv)
    if not n:
        return uv.clone(), uv.new_empty(0), uv.new_empty(0)
    query = F.normalize(sample(source, uv), dim=-1).contiguous()
    center = (
        torch.nan_to_num(pred, nan=-100000.0, posinf=-100000.0, neginf=-100000.0)
        .round()
        .contiguous()
    )
    if backend == "triton" and triton is not None and uv.is_cuda:
        result = torch.empty_like(uv)
        score = uv.new_empty(n)
        gap = uv.new_empty(n)
        h, w, c = target_normalized.shape
        _search[(n,)](
            query,
            target_normalized,
            center,
            result,
            score,
            gap,
            h,
            w,
            c,
            radius,
            triton.next_power_of_2((2 * radius + 1) ** 2),
            triton.next_power_of_2(c),
            enable_fp_fusion=False,
        )
        return result, score, gap
    h, w, _ = target_normalized.shape
    r = torch.arange(-radius, radius + 1, device=uv.device)
    yy, xx = torch.meshgrid(r, r, indexing="ij")
    offsets = torch.stack((xx.flatten(), yy.flatten()), -1)
    results = []
    scores = []
    gaps = []
    for start in range(0, n, 256):
        xy = center[start : start + 256, None].long() + offsets
        valid = (xy[..., 0] >= 0) & (xy[..., 0] < w) & (xy[..., 1] >= 0) & (xy[..., 1] < h)
        feats = target_normalized[xy[..., 1].clamp(0, h - 1), xy[..., 0].clamp(0, w - 1)]
        sim = (feats * query[start : start + 256, None]).sum(-1).masked_fill(~valid, -torch.inf)
        score, idx = sim.max(-1)
        row = torch.arange(len(idx), device=uv.device)
        best = xy[row, idx].float()
        sim = sim.masked_fill((xy - best[:, None]).abs().amax(-1) <= 2, -torch.inf)
        results.append(best)
        scores.append(score)
        gaps.append(score - sim.max(-1).values)
    return torch.cat(results), torch.cat(scores), torch.cat(gaps)


def local_match_fast(
    source,
    target,
    uv,
    pred,
    radius=12,
    source_normalized=None,
    target_normalized=None,
    cycle_px=2.0,
    min_cosine=0.65,
    backend="triton",
):
    sn = prepare(source) if source_normalized is None else source_normalized
    tn = prepare(target) if target_normalized is None else target_normalized
    xy, score, gap = search(source, tn, uv, pred, radius, backend)
    ok = torch.isfinite(pred).all(-1) & torch.isfinite(score) & (score >= min_cosine)
    if cycle_px is not None:
        back, bs, _ = search(target, sn, xy, uv, radius, backend)
        ok &= (bs >= min_cosine) & (torch.linalg.vector_norm(back - uv, dim=-1) <= cycle_px)
    return xy, score, ok, gap


def adaptive_match(
    source,
    target,
    uv,
    pred,
    source_normalized,
    target_normalized,
    max_radius=12,
    small_radius=4,
    min_gap=0.005,
    backend="triton",
):
    xy, score, ok, gap = local_match_fast(
        source,
        target,
        uv,
        pred,
        small_radius,
        source_normalized,
        target_normalized,
        backend=backend,
    )
    interior = (xy - pred.round()).abs().amax(-1) < small_radius
    confident = ok & interior & (gap >= min_gap)
    retry = torch.where(~confident)[0]
    xx, ss, vv, gg = local_match_fast(
        source,
        target,
        uv[retry],
        pred[retry],
        max_radius,
        source_normalized,
        target_normalized,
        backend=backend,
    )
    xy[retry] = xx
    score[retry] = ss
    ok[retry] = vv
    gap[retry] = gg
    return xy, score, ok, gap, {"retry_count": retry.numel(), "total": len(uv)}


def quality_selection(image, uv, stereo_conf, hand_mask, budget=128):
    """Best texture/FFS candidate in each spatial bin; no GT and no pose labels."""
    h, w = image.shape[-2:]
    gray = image.float().mean(0)
    if gray.max() > 2:
        gray = gray / 255.0
    gx = F.pad((gray[:, 2:] - gray[:, :-2]) * 0.5, (1, 1, 0, 0))
    gy = F.pad((gray[2:] - gray[:-2]) * 0.5, (0, 0, 1, 1))

    def avg(x):
        return F.avg_pool2d(x[None, None], 5, 1, 2)[0, 0]

    a, b, c = avg(gx * gx), avg(gy * gy), avg(gx * gy)
    texture = ((a + b) - torch.sqrt((a - b) ** 2 + 4 * c * c + 1e-12)) * 0.5
    x, y = uv.round().long().unbind(-1)
    x = x.clamp(0, w - 1)
    y = y.clamp(0, h - 1)
    score = texture[y, x].clamp_min(0).sqrt() * stereo_conf[y, x].clamp(0, 1)
    good = (hand_mask[y, x] < 0.5) & (stereo_conf[y, x] > 0.3) & (score > 1e-5)
    ny = max(1, int(math.sqrt(budget * h / w)))
    nx = max(1, budget // ny)
    cells = (y * ny // h).clamp_max(ny - 1) * nx + (x * nx // w).clamp_max(nx - 1)
    score = score.masked_fill(~good, -torch.inf)
    best = score.new_full((nx * ny,), -torch.inf).scatter_reduce_(
        0, cells, score, reduce="amax", include_self=True
    )
    indices = torch.arange(len(uv), device=uv.device)
    winning = good & (score == best[cells])
    first = torch.full((nx * ny,), len(uv), device=uv.device, dtype=torch.long).scatter_reduce_(
        0, cells, torch.where(winning, indices, len(uv)), reduce="amin", include_self=True
    )
    selected = torch.zeros(len(uv), device=uv.device, dtype=torch.bool)
    selected[first[first < len(uv)]] = True
    return selected, score


def joint_search(
    src_l,
    src_r,
    tgt_l_norm,
    tgt_r_norm,
    uv_l,
    uv_r,
    pred_l,
    right_xy,
    stereo_conf,
    hand_mask,
    radius=4,
):
    """Left candidate and its FFS right projection get a joint temporal score.

    The right eye is evaluated at the calibrated FFS correspondence, not searched
    independently. Normalized bilinear descriptors avoid fractional-pixel bias.
    """
    h, w, _ = tgt_l_norm.shape
    n = len(uv_l)
    if not n:
        return uv_l.clone(), uv_r.clone(), uv_l.new_empty(0), uv_l.new_empty(0)
    ql = F.normalize(sample(src_l, uv_l), dim=-1)
    qr = F.normalize(sample(src_r, uv_r), dim=-1)
    r = torch.arange(-radius, radius + 1, device=uv_l.device)
    yy, xx = torch.meshgrid(r, r, indexing="ij")
    offset = torch.stack((xx.flatten(), yy.flatten()), -1)
    lefts = []
    rights = []
    scores = []
    gaps = []
    for s in range(0, n, 128):
        xy = torch.nan_to_num(pred_l[s : s + 128], nan=-100000.0).round().long()[:, None] + offset
        valid = (xy[..., 0] >= 0) & (xy[..., 0] < w) & (xy[..., 1] >= 0) & (xy[..., 1] < h)
        x = xy[..., 0].clamp(0, w - 1)
        y = xy[..., 1].clamp(0, h - 1)
        ru = right_xy[y, x]
        valid &= (
            torch.isfinite(ru).all(-1)
            & (ru[..., 0] >= 0)
            & (ru[..., 0] < w)
            & (ru[..., 1] >= 0)
            & (ru[..., 1] < h)
            & (stereo_conf[y, x] > 0.3)
            & (hand_mask[y, x] < 0.5)
        )
        lf = tgt_l_norm[y, x]
        rf = F.normalize(sample(tgt_r_norm, torch.nan_to_num(ru.reshape(-1, 2))), dim=-1).reshape(
            *ru.shape[:-1], -1
        )
        ls = (lf * ql[s : s + 128, None]).sum(-1)
        rs = (rf * qr[s : s + 128, None]).sum(-1)
        sim = ((ls + rs) * 0.5).masked_fill(~valid | (ls < 0.65) | (rs < 0.65), -torch.inf)
        score, idx = sim.max(-1)
        row = torch.arange(len(idx), device=xy.device)
        lefts.append(xy[row, idx].float())
        rights.append(ru[row, idx])
        scores.append(score)
        sim = sim.masked_fill((xy - xy[row, idx][:, None]).abs().amax(-1) <= 2, -torch.inf)
        gaps.append(score - sim.max(-1).values)
    return torch.cat(lefts), torch.cat(rights), torch.cat(scores), torch.cat(gaps)


def joint_match(
    src_l,
    src_r,
    tgt_l_norm,
    tgt_r_norm,
    uv_l,
    uv_r,
    pred_l,
    right_xy,
    stereo_conf,
    hand_mask,
    max_radius=12,
    src_l_norm=None,
    src_r_norm=None,
):
    args = (
        src_l,
        src_r,
        tgt_l_norm,
        tgt_r_norm,
        uv_l,
        uv_r,
        pred_l,
        right_xy,
        stereo_conf,
        hand_mask,
    )
    l, r, score, gap = joint_search(*args, radius=4)
    confident = torch.isfinite(score) & (gap >= 0.005) & ((l - pred_l.round()).abs().amax(-1) < 4)
    idx = torch.where(~confident)[0]
    ll, rr, ss, gg = joint_search(
        src_l,
        src_r,
        tgt_l_norm,
        tgt_r_norm,
        uv_l[idx],
        uv_r[idx],
        pred_l[idx],
        right_xy,
        stereo_conf,
        hand_mask,
        radius=max_radius,
    )
    l[idx] = ll
    r[idx] = rr
    score[idx] = ss
    gap[idx] = gg
    # Independent reverse temporal checks in both eyes.
    sln = prepare(src_l) if src_l_norm is None else src_l_norm
    srn = prepare(src_r) if src_r_norm is None else src_r_norm
    bl, bs, _ = search(tgt_l_norm, sln, l, uv_l, 4)
    br, rs, _ = search(tgt_r_norm, srn, r, uv_r, 4)
    ok = (
        torch.isfinite(score)
        & (bs >= 0.65)
        & (rs >= 0.65)
        & (torch.linalg.vector_norm(bl - uv_l, dim=-1) <= 2)
        & (torch.linalg.vector_norm(br - uv_r, dim=-1) <= 2)
    )
    return l, r, score, ok, gap, {"retry_count": idx.numel(), "total": len(uv_l)}
