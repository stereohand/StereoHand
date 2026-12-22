"""Core-only SALAD history with auxiliary keyframes retained in the BA graph."""

import numpy as np

from .loop import LoopClosure


class CoreDatabase:
    """Normalized cosine retrieval over earlier cores; no temporal exclusion.

    History is the current core followed by its highest-scoring earlier cores.
    Early windows use all available cores, without padding or duplicate frames.
    Equal scores retain insertion order for deterministic replay.
    """

    def __init__(self, n_his):
        if not 1 <= n_his <= 15:
            raise ValueError("Core history requires 1 <= n_his <= 15")
        self.n_his = n_his
        self.ids = []
        self.vectors = []
        self.candidates = []

    def update(self, fid, descriptor):
        if self.ids and fid <= self.ids[-1]:
            raise ValueError("Core frames must be inserted once in temporal order")
        vector = np.asarray(descriptor, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(vector)
        if not np.isfinite(vector).all() or not np.isfinite(norm) or norm < 1e-8:
            raise ValueError("Invalid core SALAD descriptor")
        vector = vector / norm
        if self.vectors and vector.shape != self.vectors[0].shape:
            raise ValueError("Core SALAD descriptor dimensions changed")
        if self.vectors:
            scores = np.clip(np.stack(self.vectors) @ vector, -1.0, 1.0)
            order = np.argsort(-scores, kind="stable")[: self.n_his - 1]
            candidates = [{"frame": self.ids[i], "similarity": float(scores[i])} for i in order]
        else:
            candidates = []
        self.ids.append(fid)
        self.vectors.append(vector.copy())
        self.candidates = candidates
        return [dict(row) for row in candidates]

    def history(self):
        if not self.ids:
            raise ValueError("Core history has not been seeded")
        return [self.ids[-1]] + [row["frame"] for row in self.candidates]


def core_temporal_pairs(ids, nh, selected):
    """Only the previous reference -> selected-keyframe temporal chain.

    Stereo factors remain at every graph node. Extra retrieved history frames
    are inference context; their cross-links are constructed by verification
    after the new core is selected, not by an all-to-all window graph.
    """
    chain = [0] + [j for j in range(nh, len(ids)) if ids[j] in selected]
    pairs = {(2 * j + eye, 2 * j + 1 - eye) for j in chain for eye in (0, 1)}
    for i, j in zip(chain[:-1], chain[1:]):
        pairs.update(
            ((2 * i, 2 * j), (2 * i + 1, 2 * j + 1), (2 * j, 2 * i), (2 * j + 1, 2 * i + 1))
        )
    return pairs


class CoreRetrieval(LoopClosure):
    """Reuse geometric verification/rollback, restricting retrieval to cores."""

    edge_kind = "core_retrieval"
    receipt_filename = "core_retrieval.jsonl"

    def __init__(self, *args, n_his, **kwargs):
        super().__init__(*args, **kwargs)
        self.database = CoreDatabase(n_his)

    def register(self, fid, left_rgb, blocked=()):
        # Existing temporal neighbors remain eligible for Top-K history.
        # Their graph edges are already deduplicated by KeyframeGraph.
        return self.database.update(fid, self.describe(left_rgb))

    def history(self):
        return self.database.history()

    def summary(self):
        return dict(
            super().summary(),
            core_keyframes=list(self.database.ids),
            next_history=self.history(),
            retrieval_policy="core_cosine_topk",
            retrieval_recent_exclusion=0,
        )
