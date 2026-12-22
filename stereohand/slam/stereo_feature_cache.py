"""Bounded, model-local cache of frame-independent stereo measurements.

Only compact FFS-derived measurements are retained. Pi3's multi-view outputs
and hand predictions are always recomputed in the current window context.
"""

from collections import OrderedDict
import hashlib
import math

import torch


def _digest(tensors):
    digest = hashlib.blake2b(digest_size=24)
    for tensor in tensors:
        if tensor is None:
            digest.update(b"None;")
            continue
        value = tensor.detach().contiguous().cpu()
        digest.update(str((tuple(value.shape), str(value.dtype))).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.digest()


def stereo_features(stereo, left, right, kl, kr, transform, support):
    """Reference math, including full-resolution interpolation before sampling."""
    from stereohand.geometry import rectify, correspondence, sample_pixels

    h, w = left.shape[-2:]
    a, b, hl, hr, vl, vr = rectify(left, right, kl, kr, transform, right_support=support)
    disparity, geometry, confidence = stereo(a, b, vl, vr)
    xy, rect, valid = correspondence(disparity, hl, hr, (h // 14, w // 14), (h, w))
    conf = sample_pixels(confidence, rect, (h, w)) * valid.float()
    aligned_geo = sample_pixels(geometry, rect, (h, w))
    right_xy, rect_full, valid_full = correspondence(disparity, hl, hr, (h, w), (h, w))
    stereo_conf = sample_pixels(confidence, rect_full, (h, w))[:, 0] * valid_full[:, 0]
    return dict(
        xy=xy, conf=conf, aligned_geo=aligned_geo, right_xy=right_xy, stereo_conf=stereo_conf
    )


class StereoFeatureCache:
    def __init__(self, max_mib=512):
        if not math.isfinite(max_mib) or max_mib < 0:
            raise ValueError("stereo cache size must be finite and nonnegative")
        self.limit = int(max_mib * 1024**2)
        self.entries = OrderedDict()
        self.bytes = 0
        self.signature = None
        self.hits = self.misses = self.evictions = self.invalidations = 0

    def clear(self):
        self.entries.clear()
        self.bytes = 0

    def stats(self):
        return dict(
            hits=self.hits,
            misses=self.misses,
            evictions=self.evictions,
            invalidations=self.invalidations,
            entries=len(self.entries),
            bytes=self.bytes,
            limit_bytes=self.limit,
        )

    @torch.no_grad()
    def __call__(self, stereo, left, right, kl, kr, transform, support):
        self.last_keys = None
        if not self.limit:
            return stereo_features(stereo, left, right, kl, kr, transform, support)
        if stereo.training:
            raise ValueError("Stereo inference cache requires eval mode")
        # In-place load_state_dict/copy_ updates, module replacement, precision,
        # iteration count and device changes must invalidate cached measurements.
        signature = (
            id(stereo),
            stereo.iters,
            getattr(stereo.model.args, "max_disp", None),
            str(left.device),
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic,
            tuple(
                (name, id(t), t._version, str(t.dtype), str(t.device))
                for name, t in list(stereo.named_parameters()) + list(stereo.named_buffers())
            ),
        )
        if self.signature is not None and signature != self.signature:
            self.clear()
            self.invalidations += 1
        self.signature = signature
        # Content keys prevent stale hits across scenes, IDs, calibration changes
        # or replaced images. Copy each batch once, not once per field per frame.
        inputs = [
            x.detach().contiguous().cpu() if x is not None else None
            for x in (left, right, kl, kr, transform, support)
        ]
        keys = [
            _digest([x[i] if x is not None else None for x in inputs]) for i in range(len(left))
        ]
        self.last_keys = keys
        rows = []
        missing = []
        for i, key in enumerate(keys):
            if key in self.entries:
                self.hits += 1
                self.entries.move_to_end(key)
                rows.append(self.entries[key])
            else:
                self.misses += 1
                missing.append(i)
                rows.append(None)
        if missing:
            ix = torch.tensor(missing, device=left.device)
            args = [
                x.index_select(0, ix) if x is not None else None
                for x in (left, right, kl, kr, transform, support)
            ]
            values = stereo_features(stereo, *args)
            for j, i in enumerate(missing):
                # Clone: a single entry must not retain a whole window's storage.
                row = {name: tensor[j : j + 1].detach().clone() for name, tensor in values.items()}
                rows[i] = row
                size = sum(t.numel() * t.element_size() for t in row.values())
                if size > self.limit:
                    continue
                old = self.entries.pop(keys[i], None)
                if old is not None:
                    self.bytes -= sum(t.numel() * t.element_size() for t in old.values())
                while self.entries and self.bytes + size > self.limit:
                    _, old = self.entries.popitem(last=False)
                    self.bytes -= sum(t.numel() * t.element_size() for t in old.values())
                    self.evictions += 1
                self.entries[keys[i]] = row
                self.bytes += size
        # cat returns independent output storage: downstream edits cannot corrupt
        # future hits. Returned order follows the caller, including repeated IDs.
        return {name: torch.cat([row[name] for row in rows]) for name in rows[0]}
