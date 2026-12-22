"""Window-local, demand-driven factors with the original matching arithmetic.

Descriptors and projection inputs belong to one joint decode. Never reuse this
cache across windows. Temporal stereo gates require both eyes in one direction;
requesting either eye therefore materializes and gates the two together.
"""

import torch
from .fast_matching import prepare
from .factor_search import search, DEFAULT_BACKEND, validate_backend
from .dense_matching import background_masks, pixel_grid
from .dense_rig import Factor
from .motion import stereo_gate
from .settings import BITS, BASE, base_keep, gate_key


class FactorCache:
    @torch.no_grad()
    def __init__(self, old, pred, C, right_support, canonical, matching_backend=DEFAULT_BACKEND):
        self.matching_backend = validate_backend(matching_backend)
        self.old, self.pred, self.C, self.canonical = old, pred, C, canonical
        self.ids = old["frame_indices"]
        n = len(self.ids)
        h, w = self.h, self.w = pred["image_hw"]
        device = pred["desc"].device
        self.Q = pred["desc_conf"].reshape(n, 2, h, w).float()
        assert torch.isfinite(C).all() and torch.isfinite(self.Q).all()
        self.K = pred["K"].reshape(-1, 3, 3)
        self.E = torch.eye(4, device=device).repeat(2 * n, 1, 1)
        self.E[1::2] = pred["T_rl"]
        poses = pred["camera_poses"][:, 0].clone()
        metric = (
            torch.linalg.vector_norm(pred["T_rl"][:, :3, 3], dim=-1)
            / torch.linalg.vector_norm(
                pred["camera_poses"][:, 1, :3, 3] - pred["camera_poses"][:, 0, :3, 3], dim=-1
            )
        ).median()
        poses[:, :3, 3] *= metric
        self.poses = torch.linalg.inv(poses[0])[None] @ poses
        points = pred["points_gt_k"] * metric
        for j, idx in enumerate(self.ids):
            if idx not in canonical:
                canonical[idx] = (points[j].clone(), pred["points_gt_k_valid"][j].clone())
        self.norm = prepare(pred["desc"])
        self.dilated_bg = background_masks(pred)
        hand = pred["mask"]["pred_hand_masks"][0].amax(1) > 0.5
        right_hand = torch.zeros_like(hand)
        right_conf = torch.zeros_like(pred["stereo_conf"])
        for j in range(n):
            uv = pred["right_xy"][j]
            ok = (
                torch.isfinite(uv).all(-1)
                & (uv[..., 0] >= 0)
                & (uv[..., 0] < w)
                & (uv[..., 1] >= 0)
                & (uv[..., 1] < h)
            )
            xy = uv[ok].round().long()
            index = xy[:, 1].clamp(0, h - 1) * w + xy[:, 0].clamp(0, w - 1)
            right_hand[j].reshape(-1)[index[hand[j][ok]]] = True
            right_conf[j].reshape(-1).scatter_reduce_(
                0, index, pred["stereo_conf"][j][ok], reduce="amax", include_self=True
            )
        self.bare_bg = ~torch.stack((hand, right_hand), 1)
        self.support = torch.ones((n, 2, h, w), device=device, dtype=torch.bool)
        self.support[:, 1] = right_support.to(device).bool()
        self.fconf = torch.stack((pred["stereo_conf"], right_conf), 1)
        self.uvgrid = pixel_grid(h, w, device)
        self.spec = dict(BASE, hand=False)
        self.gate = gate_key(self.spec)
        self.items, self.sources = {}, {}
        self.search_calls = 0

    def _source(self, s):
        if s not in self.sources:
            i, eye = divmod(s, 2)
            points, valid = self.canonical[self.ids[i]]
            points, valid = points[eye].reshape(-1, 3), valid[eye].reshape(-1)
            mandatory = valid & torch.isfinite(points).all(-1) & (points[:, 2] > 0.01)
            indices = torch.where(mandatory)[0]
            xyz, uv = points[mandatory], self.uvgrid[mandatory]
            rig = (xyz - self.E[s, :3, 3]) @ self.E[s, :3, :3]
            world = rig @ self.poses[i, :3, :3].T + self.poses[i, :3, 3]
            self.sources[s] = indices, xyz, uv, world
        return self.sources[s]

    def _build(self, s, t):
        h, w, pred = self.h, self.w, self.pred
        i, es = divmod(s, 2)
        j, et = divmod(t, 2)
        tp, tv = self.canonical[self.ids[j]]
        tp, tv = tp[et].reshape(-1, 3), tv[et].reshape(-1)
        source_ids, xyz, src, world = self._source(s)
        target = (world - self.poses[j, :3, 3]) @ self.poses[j, :3, :3]
        target = target @ self.E[t, :3, :3].T + self.E[t, :3, 3]
        p = target @ self.K[t].T
        initial = p[:, :2] / p[:, 2:].clamp_min(1e-5)
        ok = (
            (target[:, 2] > 0.01)
            & torch.isfinite(initial).all(-1)
            & (initial[:, 0] >= -12)
            & (initial[:, 0] < w + 12)
            & (initial[:, 1] >= -12)
            & (initial[:, 1] < h + 12)
        )
        source_ids, xyz, src, initial, target = [
            v[ok] for v in (source_ids, xyz, src, initial, target)
        ]
        xy, score, _ = search(
            pred["desc"][i, es], self.norm[j, et], src, initial, 12, backend=self.matching_backend
        )
        back, backscore, _ = search(
            pred["desc"][j, et], self.norm[i, es], xy, src, 12, backend=self.matching_backend
        )
        self.search_calls += 2
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        ti = xy[:, 1].long().clamp(0, h - 1) * w + xy[:, 0].long().clamp(0, w - 1)
        ok = (
            inside
            & tv[ti]
            & torch.isfinite(tp[ti]).all(-1)
            & (tp[ti, 2] > 0.01)
            & torch.isfinite(score)
            & torch.isfinite(backscore)
        )
        source_ids, xyz, xy, ti, target, score, backscore, src, back = [
            v[ok] for v in (source_ids, xyz, xy, ti, target, score, backscore, src, back)
        ]
        masks = {
            "hand": self.bare_bg[i, es].reshape(-1)[source_ids]
            & self.bare_bg[j, et].reshape(-1)[ti],
            "dilation": self.dilated_bg[i, es].reshape(-1)[source_ids]
            & self.dilated_bg[j, et].reshape(-1)[ti],
            "depth": (xyz[:, 2] > 0.03)
            & (xyz[:, 2] < 30)
            & (tp[ti, 2] > 0.03)
            & (tp[ti, 2] < 30)
            & (target[:, 2] > 0.03),
            "support": self.support[i, es].reshape(-1)[source_ids]
            & self.support[j, et].reshape(-1)[ti],
            "cosine": (score >= 0.65) & (backscore >= 0.65),
            "cycle": torch.linalg.vector_norm(back - src, dim=-1) <= 2,
        }
        flags = torch.zeros(len(xyz), device=xyz.device, dtype=torch.uint8)
        for key, mask in masks.items():
            flags |= mask.to(torch.uint8) * BITS[key]
        data = torch.cat((xyz, xy, tp[ti, 2:].log(), score[:, None].clamp(0, 1)), -1).contiguous()
        return {
            "source": s,
            "target": t,
            "data": data,
            "source_index": source_ids,
            "flags": flags,
            "C": torch.minimum(
                self.C[i, es].reshape(-1)[source_ids], self.C[j, et].reshape(-1)[ti]
            ),
            "Q": torch.sqrt(self.Q[i, es].reshape(-1)[source_ids] * self.Q[j, et].reshape(-1)[ti]),
            "FFS": torch.minimum(
                self.fconf[i, es].reshape(-1)[source_ids], self.fconf[j, et].reshape(-1)[ti]
            ),
            "stereo_gates": {
                self.gate: torch.ones(len(data), device=data.device, dtype=torch.bool)
            },
        }

    @torch.no_grad()
    def get(self, s, t):
        if (s, t) not in self.items:
            if s // 2 == t // 2:
                self.items[s, t] = self._build(s, t)
            else:
                if s % 2 != t % 2:
                    raise ValueError("Temporal factors must connect the same eye")
                left_pair = (s // 2 * 2, t // 2 * 2)
                right_pair = (left_pair[0] + 1, left_pair[1] + 1)
                left, right = self._build(*left_pair), self._build(*right_pair)
                lk, rk = base_keep(left["flags"], self.spec), base_keep(right["flags"], self.spec)
                gl, gr, _ = stereo_gate(
                    Factor(*left_pair, left["data"][lk]),
                    Factor(*right_pair, right["data"][rk]),
                    self.K,
                    self.pred["right_xy"][s // 2],
                    self.pred["right_xy"][t // 2],
                    self.h,
                    self.w,
                )
                left["stereo_gates"][self.gate][lk] = gl
                right["stereo_gates"][self.gate][rk] = gr
                self.items[left_pair], self.items[right_pair] = left, right
        return self.items[s, t]

    def pack(self, pairs):
        items = [self.get(s, t) for s, t in pairs]
        packed = {
            k: self.old[k]
            for k in ("frame_indices", "source_frame_ids", "new_keyframes", "decisions")
        }
        packed.update(
            K=self.K, E=self.E, pred_poses=self.poses, factors=items, confidence_quantiles={}
        )
        return packed


def temporal_edges(i, j):
    return ((2 * i, 2 * j), (2 * i + 1, 2 * j + 1), (2 * j, 2 * i), (2 * j + 1, 2 * i + 1))


def promoted_keyframes(selected, policy):
    if policy not in ("all", "window_last"):
        raise ValueError("Unknown keyframe_persistence")
    return ({max(selected)} if selected else set()) if policy == "window_last" else set(selected)


def required_pairs(ids, nh, selected, global_enabled, persistence="all", topology="dense"):
    """Same local topology and all eligible global edges as the eager runner."""
    n = len(ids)
    local = [0] + list(range(nh, n))
    wanted = {(2 * i + eye, 2 * i + 1 - eye) for i in local for eye in (0, 1)}
    for i, j in zip(local[:-1], local[1:]):
        wanted.update(temporal_edges(i, j))
    ref = 0
    for j in local[1:]:
        wanted.update(temporal_edges(ref, j))
        if ids[j] in selected:
            ref = j
    promoted = promoted_keyframes(selected, persistence)
    if topology not in ("dense", "core_aux"):
        raise ValueError("Unknown keyframe topology")
    if topology == "core_aux":
        if persistence != "all":
            raise ValueError("Core/aux topology must retain all selected keyframes")
        if global_enabled:
            from .core_keyframes import core_temporal_pairs

            wanted.update(core_temporal_pairs(ids, nh, selected))
        return wanted
    if global_enabled:
        eligible = set(ids[:nh]) | promoted
        for i in range(n):
            if ids[i] not in eligible:
                continue
            wanted.update(((2 * i, 2 * i + 1), (2 * i + 1, 2 * i)))
            for j in range(i + 1, n):
                if ids[j] in eligible:
                    wanted.update(temporal_edges(i, j))
    return wanted


@torch.no_grad()
def build_tracking_factors(
    old,
    pred,
    C,
    support,
    canonical,
    selector,
    data,
    spec,
    nh,
    global_enabled,
    matching_backend=DEFAULT_BACKEND,
    persistence="all",
    topology="dense",
):
    cache = FactorCache(old, pred, C, support, canonical, matching_backend=matching_backend)
    decisions = selector.decide(
        old["frame_indices"],
        pred,
        data,
        {},
        spec,
        nh=nh,
        factor_provider=cache.get,
        normalized_desc=cache.norm,
        canonical=canonical,
    )
    selected = {d["frame"] for d in decisions if d["is_keyframe"]}
    wanted = required_pairs(
        old["frame_indices"], nh, selected, global_enabled, persistence, topology
    )
    # Preserve the eager runner's insertion order: adjacent temporal edges
    # precede the remaining complete graph, which affects solver reductions.
    order = [(f["source"], f["target"]) for f in old["factors"]]
    if not wanted.issubset(set(order)):
        raise ValueError("Candidate edge list does not cover tracking topology")
    packed = cache.pack([st for st in order if st in wanted])
    stats = {
        "candidate_directed_factors": len(order),
        "built_directed_factors": len(cache.items),
        "retained_directed_factors": len(packed["factors"]),
        "search_calls": cache.search_calls,
        "source_geometry_preparations": len(cache.sources),
    }
    return packed, decisions, stats
