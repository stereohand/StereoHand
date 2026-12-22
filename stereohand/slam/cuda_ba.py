"""Fused fixed-rig CUDA linearization with FP64 deterministic reductions.

Keep the eight independent per-edge derivatives (pose difference + two scales).
The small edge matrices are mapped into the global system on device. Point
arrays remain owned by the graph: no full-graph concatenate or CPU staging.
"""

from functools import lru_cache
from pathlib import Path
import torch


@lru_cache(maxsize=1)
def extension():
    from torch.utils.cpp_extension import load

    return load(
        name="stereohand_rig_ba_v1",
        sources=[str(Path(__file__).parent / "csrc" / "rig_ba.cu")],
        extra_cuda_cflags=["-O3", "--fmad=false"],
        verbose=False,
    )


class CudaNormalEquations:
    def __init__(self, factors, pi, si, dim, device):
        self.ext = extension()
        self.dim = dim
        self.data = [f.data.contiguous() for f in factors]  # Own pointer lifetimes.
        if any(
            x.device != device or x.dtype != torch.float32 or x.shape[1] != 7 for x in self.data
        ):
            raise ValueError("CUDA BA factors must be [N,7] float32 on the pose device")

        def tensor(x):
            return torch.tensor(x, device=device, dtype=torch.int64)

        self.pointers = tensor([x.data_ptr() for x in self.data])
        self.counts = tensor([len(x) for x in self.data])
        self.pairs = tensor([(f.source, f.target) for f in factors])
        tiles = []
        offsets = [0]
        rows = []
        cols = []
        values = []
        # Mapping from eight edge coordinates into global parameter coordinates.
        # Same-time rig pose terms cancel exactly before reduction.
        for e, f in enumerate(factors):
            tiles.extend((e, start) for start in range(0, len(f.data), 128))
            offsets.append(len(tiles))
            entries = {}
            for frame, sign in ((f.source // 2, 1.0), (f.target // 2, -1.0)):
                if frame in pi:
                    for k in range(6):
                        entries[k, pi[frame] + k] = entries.get((k, pi[frame] + k), 0.0) + sign
            for k, v in ((6, f.source), (7, f.target)):
                if v in si:
                    entries[k, si[v]] = entries.get((k, si[v]), 0.0) + 1.0
            entries = [(k, c, v) for (k, c), v in entries.items() if v]
            for k, c, v in entries:
                rows.append(e * 8 + k)
                cols.append(c)
                values.append(v)
        self.tiles = tensor(tiles)
        self.offsets = tensor(offsets)
        # Assemble with precomputed flattened indices. No Python factor loop per iteration.
        per_edge = [[] for _ in factors]
        for r, c, v in zip(rows, cols, values):
            per_edge[r // 8].append((r % 8, c, v))
        hs = []
        hd = []
        hw = []
        gs = []
        gd = []
        gw = []
        for e, entries in enumerate(per_edge):
            for a, c, v in entries:
                gs.append(e * 8 + a)
                gd.append(c)
                gw.append(v)
                for b, d, w in entries:
                    hs.append(e * 64 + a * 8 + b)
                    hd.append(c * dim + d)
                    hw.append(v * w)
        self.hs, self.hd, self.gs, self.gd = map(tensor, (hs, hd, gs, gd))
        self.hw = torch.tensor(hw, device=device, dtype=torch.float64)
        self.gw = torch.tensor(gw, device=device, dtype=torch.float64)
        self.triu = torch.triu_indices(8, 8, device=device)

    def stats(self, T, scale, K, E, normal, huber):
        if any(x.device != T.device or x.dtype != torch.float32 for x in (T, scale, K, E)):
            raise ValueError("CUDA BA geometry must share a float32 CUDA device")
        if (
            T.shape[1:] != (4, 4)
            or scale.shape != (len(T) * 2,)
            or K.shape != (len(T) * 2, 3, 3)
            or E.shape != (len(T) * 2, 4, 4)
        ):
            raise ValueError("Inconsistent stereo rig dimensions")
        return self.ext.stats(
            self.pointers,
            self.counts,
            self.pairs,
            self.tiles,
            self.offsets,
            T.contiguous(),
            scale.contiguous(),
            K.contiguous(),
            E.contiguous(),
            normal,
            huber,
        )

    def cost(self, T, scale, K, E, huber):
        values = self.stats(T, scale, K, E, False, huber).sum(0).cpu().tolist()
        return values[0], int(values[1])

    def normal(self, T, scale, K, E, huber):
        stats = self.stats(T, scale, K, E, True, huber)
        Hedges = stats.new_zeros((len(self.data), 8, 8))
        a, b = self.triu
        Hedges[:, a, b] = stats[:, :36]
        Hedges[:, b, a] = stats[:, :36]
        H = stats.new_zeros(self.dim * self.dim)
        g = stats.new_zeros(self.dim)
        H.index_add_(0, self.hd, Hedges.reshape(-1)[self.hs] * self.hw)
        g.index_add_(0, self.gd, stats[:, 36:44].reshape(-1)[self.gs] * self.gw)
        return H.reshape(self.dim, self.dim), g
