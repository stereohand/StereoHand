"""Online stereo keyframe graph. Avoid shadowing FoundationStereo's core package."""

import numpy as np
import torch
from .dense_rig import Factor, solve


def select_history(keys, n_his, n_new):
    if n_his < 1 or n_new < 1 or n_his + n_new > 16:
        raise ValueError("Require positive N_his,N_new with sum <=16")
    if not keys:
        raise ValueError("Reference KF required")
    return [keys[-1]] + list(reversed(keys[max(0, len(keys) - n_his) : -1]))


class KeyframeGraph:
    def __init__(self, device="cuda", max_iters=10, gpu_cache_gib=8, backend=None):
        self.device = device
        self.max_iters = max_iters
        self.nodes = {}
        self.edges = {}
        self.receipts = []
        self.cache_limit = int(gpu_cache_gib * 1024**3)
        self.cache_bytes = 0
        self.backend = backend

    def add_node(self, fid, K, E, scale):
        if fid not in self.nodes:
            self.nodes[fid] = (
                K.detach().to(self.device).clone(),
                E.detach().to(self.device).clone(),
                scale.detach().to(self.device).clone(),
            )

    def add_edges(self, ids, factors, allowed, kind="history"):
        added = []
        for f in factors:
            a, b = ids[f.source // 2], ids[f.target // 2]
            if a not in allowed or b not in allowed or a not in self.nodes or b not in self.nodes:
                continue
            key = (a, f.source % 2, b, f.target % 2)
            if key in self.edges or len(f.data) < 32:
                continue
            size = f.data.numel() * f.data.element_size()
            target = self.device if self.cache_bytes + size <= self.cache_limit else "cpu"
            data = f.data.detach().to(target).clone()
            if data.is_cuda:
                self.cache_bytes += size
            self.edges[key] = (data, kind)
            added.append(key)
        return added

    def remove_edges(self, keys):
        for key in keys:
            data, _ = self.edges.pop(key)
            if data.is_cuda:
                self.cache_bytes -= data.numel() * data.element_size()

    def optimize(self, store):
        ids = sorted(self.nodes)
        index = {f: i for i, f in enumerate(ids)}
        if len(ids) < 2:
            return {"accepted": False, "reason": "fewer_than_two_keyframes"}
        T = torch.tensor(
            np.stack([store.world(f) for f in ids]), device=self.device, dtype=torch.float32
        )
        K = torch.cat([self.nodes[f][0] for f in ids]).to(self.device)
        E = torch.cat([self.nodes[f][1] for f in ids]).to(self.device)
        scales = torch.cat([self.nodes[f][2] for f in ids]).to(self.device)
        factors = [
            Factor(2 * index[a] + ea, 2 * index[b] + eb, data.to(self.device))
            for (a, ea, b, eb), (data, _) in self.edges.items()
        ]
        participating = {x // 2 for f in factors for x in (f.source, f.target)}
        # Never silently align disconnected components independently in this run.
        reachable = {0}
        changed = True
        while changed:
            previous = len(reachable)
            for f in factors:
                a, b = f.source // 2, f.target // 2
                if a in reachable or b in reachable:
                    reachable.update((a, b))
            changed = len(reachable) > previous
        if participating != set(range(len(ids))) or reachable != set(range(len(ids))):
            return {
                "accepted": False,
                "reason": "disconnected_global_graph",
                "nodes": len(ids),
                "connected": len(reachable),
            }
        try:
            newT, newS, rec = solve(
                T,
                scales,
                K,
                E,
                factors,
                max_iters=self.max_iters,
                stop_relative=True,
                backend=self.backend,
            )
        except (RuntimeError, ValueError) as ex:
            return {"accepted": False, "reason": str(ex)}
        good = bool(
            rec.get("accepted")
            and rec["cost_after"] < rec["cost_before"]
            and rec.get("invalid_projections", 0) == 0
            and torch.isfinite(newT).all()
            and torch.isfinite(newS).all()
        )
        rec.update(
            applied=good,
            nodes=len(ids),
            edge_count=len(self.edges),
            acceptance="finite cost decrease, zero invalid projections; convergence reported separately",
        )
        if good:
            poses_cpu = newT.cpu().numpy()
            for i, fid in enumerate(ids):
                store.update_keyframe(fid, poses_cpu[i])
                k, e, _ = self.nodes[fid]
                self.nodes[fid] = (k, e, newS[2 * i : 2 * i + 2].detach().clone())
        rec["gpu_cached_factor_bytes"] = self.cache_bytes
        self.receipts.append(rec)
        return rec
