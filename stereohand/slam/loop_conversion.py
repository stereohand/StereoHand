"""Compact loop factors on their device before passing observations to CPU PnP."""

import torch
from .dense_rig import Factor
from .settings import base_keep, gate_key


@torch.no_grad()
def convert_loop_factors(batch, ids, canonical, motion_scores, spec, width):
    converted = {}
    for item in batch["factors"]:
        s, t = item["source"], item["target"]
        if s // 2 == t // 2:
            continue
        raw = item["data"]
        device = raw.device
        si = item["source_index"]
        uv = raw[:, 3:5].long()
        ti = uv[:, 1] * width + uv[:, 0]
        sp, sv = canonical[ids[s // 2]]
        tp, tv = canonical[ids[t // 2]]
        source = sp[s % 2].reshape(-1, 3)[si.to(sp.device)].to(device)
        target = tp[t % 2].reshape(-1, 3)[ti.to(tp.device)].to(device)
        keep = base_keep(item["flags"], spec) & item["stereo_gates"][gate_key(spec)]
        keep &= sv[s % 2].reshape(-1)[si.to(sv.device)].to(device)
        keep &= tv[t % 2].reshape(-1)[ti.to(tv.device)].to(device)
        keep &= torch.isfinite(source).all(-1) & torch.isfinite(target).all(-1)
        keep &= (
            (source[:, 2] > 0.03)
            & (source[:, 2] < 30)
            & (target[:, 2] > 0.03)
            & (target[:, 2] < 30)
        )
        keep &= motion_scores[ids[s // 2], s % 2, si] >= 0.6
        keep &= motion_scores[ids[t // 2], t % 2, ti] >= 0.6
        # One compact transfer. Preserve observation order and the reference CPU
        # log implementation; switching log to CUDA can change factor bytes.
        columns = raw.shape[1]
        packed = torch.cat((raw[keep], source[keep], target[keep, 2:3]), dim=1).cpu()
        data = packed[:, :columns].clone()
        data[:, :3] = packed[:, columns : columns + 3]
        data[:, 5] = packed[:, columns + 3].clamp_min(1e-9).log()
        converted[s, t] = Factor(s, t, data)
    return converted
