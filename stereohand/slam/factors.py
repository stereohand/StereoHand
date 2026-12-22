import torch
from .fast_matching import prepare
from .factor_search import search, DEFAULT_BACKEND, validate_backend
from .dense_matching import background_masks, pixel_grid
from .dense_rig import Factor
from .motion import stereo_gate
from .settings import BITS, BASE as SPEC, base_keep, gate_key


@torch.no_grad()
def build_factors(
    old,
    pred,
    C,
    right_support,
    canonical,
    keep_on_device=True,
    use_hand_masks=True,
    matching_backend=DEFAULT_BACKEND,
):
    validate_backend(matching_backend)
    ids = old["frame_indices"]
    n = len(ids)
    h, w = pred["image_hw"]
    Q = pred["desc_conf"].reshape(n, 2, h, w).float()
    assert torch.isfinite(C).all() and torch.isfinite(Q).all()
    K = pred["K"].reshape(-1, 3, 3)
    E = torch.eye(4, device="cuda").repeat(2 * n, 1, 1)
    E[1::2] = pred["T_rl"]
    poses = pred["camera_poses"][:, 0].clone()
    metric = (
        torch.linalg.vector_norm(pred["T_rl"][:, :3, 3], dim=-1)
        / torch.linalg.vector_norm(
            pred["camera_poses"][:, 1, :3, 3] - pred["camera_poses"][:, 0, :3, 3], dim=-1
        )
    ).median()
    poses[:, :3, 3] *= metric
    poses = torch.linalg.inv(poses[0])[None] @ poses
    points = pred["points_gt_k"] * metric
    valid = pred["points_gt_k_valid"]
    desc = pred["desc"]
    norm = prepare(desc)
    for j, idx in enumerate(ids):
        if idx not in canonical:
            canonical[idx] = (points[j].clone(), valid[j].clone())
    dilated_bg = (
        background_masks(pred)
        if use_hand_masks
        else torch.ones((n, 2, h, w), device=C.device, dtype=torch.bool)
    )
    hand = (
        pred["mask"]["pred_hand_masks"][0].amax(1) > 0.5
        if use_hand_masks
        else torch.zeros((n, h, w), device=C.device, dtype=torch.bool)
    )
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
    bare_bg = ~torch.stack((hand, right_hand), 1)
    support = torch.ones((n, 2, h, w), device="cuda", dtype=torch.bool)
    support[:, 1] = right_support.cuda().bool()
    fconf = torch.stack((pred["stereo_conf"], right_conf), 1)
    uvgrid = pixel_grid(h, w, "cuda")
    items = []
    for orig in old["factors"]:
        s, t = orig["source"], orig["target"]
        i, j = s // 2, t // 2
        es, et = s % 2, t % 2
        sp, sv = canonical[ids[i]]
        tp, tv = canonical[ids[j]]
        sp, sv, tp, tv = (
            sp[es].reshape(-1, 3),
            sv[es].reshape(-1),
            tp[et].reshape(-1, 3),
            tv[et].reshape(-1),
        )
        # Positive depth >.01 matches the solver's cheirality requirement.
        mandatory = sv & torch.isfinite(sp).all(-1) & (sp[:, 2] > 0.01)
        source_ids = torch.where(mandatory)[0]
        xyz = sp[mandatory]
        src = uvgrid[mandatory]
        rig = (xyz - E[s, :3, 3]) @ E[s, :3, :3]
        world = rig @ poses[i, :3, :3].T + poses[i, :3, 3]
        target = (world - poses[j, :3, 3]) @ poses[j, :3, :3]
        target = target @ E[t, :3, :3].T + E[t, :3, 3]
        p = target @ K[t].T
        initial = p[:, :2] / p[:, 2:].clamp_min(1e-5)
        ok = (
            (target[:, 2] > 0.01)
            & torch.isfinite(initial).all(-1)
            & (initial[:, 0] >= -12)
            & (initial[:, 0] < w + 12)
            & (initial[:, 1] >= -12)
            & (initial[:, 1] < h + 12)
        )
        source_ids, xyz, src, initial, target = (
            source_ids[ok],
            xyz[ok],
            src[ok],
            initial[ok],
            target[ok],
        )
        xy, score, _ = search(desc[i, es], norm[j, et], src, initial, 12, backend=matching_backend)
        back, backscore, _ = search(desc[j, et], norm[i, es], xy, src, 12, backend=matching_backend)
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
            "hand": bare_bg[i, es].reshape(-1)[source_ids] & bare_bg[j, et].reshape(-1)[ti],
            "dilation": dilated_bg[i, es].reshape(-1)[source_ids]
            & dilated_bg[j, et].reshape(-1)[ti],
            "depth": (xyz[:, 2] > 0.03)
            & (xyz[:, 2] < 30)
            & (tp[ti, 2] > 0.03)
            & (tp[ti, 2] < 30)
            & (target[:, 2] > 0.03),
            "support": support[i, es].reshape(-1)[source_ids] & support[j, et].reshape(-1)[ti],
            "cosine": (score >= 0.65) & (backscore >= 0.65),
            "cycle": torch.linalg.vector_norm(back - src, dim=-1) <= 2,
        }
        flags = torch.zeros(len(xyz), device="cuda", dtype=torch.uint8)
        for key, mask in masks.items():
            flags |= mask.to(torch.uint8) * BITS[key]
        data = torch.cat((xyz, xy, tp[ti, 2:].log(), score[:, None].clamp(0, 1)), -1).contiguous()
        items.append(
            {
                "source": s,
                "target": t,
                "data": data,
                "source_index": source_ids,
                "flags": flags,
                "C": torch.minimum(C[i, es].reshape(-1)[source_ids], C[j, et].reshape(-1)[ti]),
                "Q": torch.sqrt(Q[i, es].reshape(-1)[source_ids] * Q[j, et].reshape(-1)[ti]),
                "FFS": torch.minimum(
                    fconf[i, es].reshape(-1)[source_ids], fconf[j, et].reshape(-1)[ti]
                ),
            }
        )
    # Stereo quality gates must be recomputed when an upstream mask is removed.
    unique_specs = {gate_key(dict(SPEC, hand=False)): dict(SPEC, hand=False)}
    bypair = {(p["source"], p["target"]): p for p in items}
    for key, spec in unique_specs.items():
        factors = {
            st: Factor(*st, item["data"][base_keep(item["flags"], spec)])
            for st, item in bypair.items()
        }
        keepby = {st: base_keep(item["flags"], spec) for st, item in bypair.items()}
        for item in items:
            item.setdefault("stereo_gates", {})[key] = torch.ones(
                len(item["data"]), device="cuda", dtype=torch.bool
            )
        for st, left in factors.items():
            s, t = st
            if s % 2 or t % 2 or s // 2 == t // 2:
                continue
            right = factors[s + 1, t + 1]
            gl, gr, _ = stereo_gate(
                left, right, K, pred["right_xy"][s // 2], pred["right_xy"][t // 2], h, w
            )
            bypair[st]["stereo_gates"][key][keepby[st]] = gl
            bypair[s + 1, t + 1]["stereo_gates"][key][keepby[s + 1, t + 1]] = gr
    quantiles = {}

    def cpu(x):
        if torch.is_tensor(x):
            return x.cpu()
        if isinstance(x, dict):
            return {k: cpu(v) for k, v in x.items()}
        if isinstance(x, list):
            return [cpu(v) for v in x]
        return x

    old = dict(old, K=K, E=E, pred_poses=poses)
    packed = {
        k: old[k]
        for k in (
            "frame_indices",
            "source_frame_ids",
            "K",
            "E",
            "pred_poses",
            "new_keyframes",
            "decisions",
        )
    }
    packed.update(factors=items, confidence_quantiles=quantiles)
    return packed if keep_on_device else cpu(packed)
