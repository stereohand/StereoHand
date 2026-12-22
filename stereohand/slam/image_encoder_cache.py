"""Bounded image-only Pi3 encoding cache; joint decoding is never cached.

Content keys reuse the stereo cache's image/calibration digest. A partial miss
executes the ORIGINAL full batch, retaining its numerical batching behavior.
Only all-hit windows skip the encoder. Returned storage never aliases entries.
"""

from collections import OrderedDict
import math
import torch


class ImageEncoderCache:
    def __init__(self, max_mib=0):
        if not math.isfinite(max_mib) or max_mib < 0:
            raise ValueError("Encoder cache size must be finite and nonnegative")
        self.limit = int(max_mib * 1024**2)
        self.entries = OrderedDict()
        self.keys = None
        self.signature = None
        self.bytes = self.hits = self.misses = self.evictions = 0
        self.skipped_batches = self.encoded_batches = self.invalidations = 0

    def stats(self):
        return dict(
            limit_bytes=self.limit,
            bytes=self.bytes,
            entries=len(self.entries),
            hits=self.hits,
            misses=self.misses,
            evictions=self.evictions,
            skipped_batches=self.skipped_batches,
            encoded_batches=self.encoded_batches,
            invalidations=self.invalidations,
        )

    @torch.no_grad()
    def __call__(self, model, images):
        encoder = model.encoder
        if not self.limit or self.keys is None:
            return encoder(images, is_training=True)
        if encoder.training:
            raise ValueError("Image encoder cache requires eval mode")
        keys = [(key, eye) for key in self.keys for eye in (0, 1)]
        if len(keys) != len(images):
            raise ValueError("Encoder keys do not match interleaved stereo images")
        signature = (
            id(encoder),
            tuple(images.shape[1:]),
            images.dtype,
            images.device,
            torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"),
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic,
            tuple(
                (id(x), x._version, x.dtype, x.device)
                for x in [
                    model.image_mean,
                    model.image_std,
                    *encoder.parameters(),
                    *encoder.buffers(),
                ]
            ),
        )
        if self.signature is not None and self.signature != signature:
            self.entries.clear()
            self.bytes = 0
            self.invalidations += 1
        self.signature = signature
        hit = [key in self.entries for key in keys]
        self.hits += sum(hit)
        self.misses += len(hit) - sum(hit)
        if all(hit):
            self.skipped_batches += 1
            for key in keys:
                self.entries.move_to_end(key)
            return {"x_norm_patchtokens": torch.cat([self.entries[key] for key in keys])}
        self.encoded_batches += 1
        output = encoder(images, is_training=True)
        patches = output["x_norm_patchtokens"] if isinstance(output, dict) else output
        for i, key in enumerate(keys):
            value = patches[i : i + 1].detach().clone()
            size = value.numel() * value.element_size()
            if size > self.limit:
                continue
            old = self.entries.pop(key, None)
            if old is not None:
                self.bytes -= old.numel() * old.element_size()
            while self.entries and self.bytes + size > self.limit:
                _, old = self.entries.popitem(last=False)
                self.bytes -= old.numel() * old.element_size()
                self.evictions += 1
            self.entries[key] = value
            self.bytes += size
        return output
