from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F
from .geometry import pixel_grid, sample_pixels


class FrozenPi3(nn.Module):
    def __init__(self, repo, checkpoint, dtype=torch.bfloat16, variant="Pi3"):
        super().__init__()
        sys.path.insert(0, str(Path(repo).resolve()))
        from pi3.models.pi3 import Pi3
        from pi3.models.pi3x import Pi3X
        from safetensors.torch import load_file

        assert variant in ("Pi3", "Pi3X")
        self.variant = variant
        self.model = Pi3() if variant == "Pi3" else Pi3X()
        state = load_file(checkpoint)
        self.model.load_state_dict(state, strict=True)
        # Strict loading prevents mixing the Pi3 and Pi3X assets.
        self.model.requires_grad_(False).eval().to(dtype=dtype)
        self.dtype = dtype

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, images, return_taps=True):
        b, n, v, c, h, w = images.shape
        assert v == 2 and h % 14 == 0 and w % 14 == 0
        m = self.model
        x = images.reshape(b, n * 2, c, h, w).to(self.dtype)
        x = (x - m.image_mean) / m.image_std
        states = {}
        handles = []
        for i in [6, 7, 14, 15, 22, 23, 34, 35] if return_taps else []:
            handles.append(
                m.decoder[i].register_forward_hook(
                    lambda mod, args, out, i=i: states.__setitem__(i, out.detach())
                )
            )
        try:
            if self.variant == "Pi3X":
                hidden, poses, _, use_pose, _ = m.encode(x, with_prior=False)
                m.decode(
                    hidden.reshape(b, n * 2, -1, m.dec_embed_dim), n * 2, h, w, poses, use_pose
                )
            else:
                encoder_cache = getattr(self, "image_encoder_cache", None)
                inputs = x.reshape(b * n * 2, c, h, w)
                hidden = (
                    encoder_cache(m, inputs)
                    if encoder_cache is not None
                    else m.encoder(inputs, is_training=True)
                )
                if isinstance(hidden, dict):
                    hidden = hidden["x_norm_patchtokens"]
                m.decode(hidden, n * 2, h, w)
        finally:
            for handle in handles:
                handle.remove()
        if not return_taps:
            return []
        taps = []
        for i in [6, 14, 22, 34]:
            pair = [
                states[j].reshape(b, n, 2, -1, 1024)[..., m.patch_start_idx :, :]
                for j in [i, i + 1]
            ]
            taps.append(
                torch.cat(pair, -1)
                .permute(0, 1, 2, 4, 3)
                .reshape(b, n, 2, 2048, h // 14, w // 14)
                .float()
            )
        return taps


class FrozenStereo(nn.Module):
    def __init__(self, repo, checkpoint, iters=8):
        super().__init__()
        sys.path.insert(0, str(Path(repo).resolve()))
        # Local trusted upstream serialized checkpoint, never untrusted uploads.
        self.model = (
            torch.load(checkpoint, map_location="cpu", weights_only=False)
            .requires_grad_(False)
            .eval()
        )
        self.model.args.max_disp = 192
        self.iters = iters
        self.feature_channels = self.model.update_block.disp_head.conv[0].in_channels

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def _run(self, left, right, return_geometry=True):
        h, w = left.shape[-2:]
        ph = (-h) % 32
        pw = (-w) % 32
        held = {}
        hook = (
            self.model.update_block.register_forward_hook(
                lambda m, a, o: held.__setitem__(
                    "geo", (o[0][0] if isinstance(o[0], (list, tuple)) else o[0]).detach()
                )
            )
            if return_geometry
            else None
        )
        try:
            with torch.autocast("cuda", dtype=torch.float16):
                d = self.model(
                    F.pad(left * 255, (0, pw, 0, ph)),
                    F.pad(right * 255, (0, pw, 0, ph)),
                    iters=self.iters,
                    test_mode=True,
                    optimize_build_volume="pytorch1",
                )
        finally:
            if hook is not None:
                hook.remove()
        if not return_geometry:
            return d.float()[..., :h, :w], None
        assert held["geo"].ndim == 4 and held["geo"].shape[1] == self.feature_channels
        g = F.interpolate(
            held["geo"].float(), size=(h + ph, w + pw), mode="bilinear", align_corners=False
        )[..., :h, :w]
        return d.float()[..., :h, :w], g

    @torch.no_grad()
    def forward(self, left, right, valid_left, valid_right):
        # Chunk per synchronized pair; never build a stereo volume across time or scenes.
        ds = []
        gs = []
        cs = []
        for a, b, vl, vr in zip(left, right, valid_left, valid_right):
            d, g = self._run(a[None], b[None])
            dr, _ = self._run(
                b[None].flip(-1),
                a[None].flip(-1),
                return_geometry=not getattr(self, "skip_reverse_geometry", False),
            )
            dr = dr.flip(-1)
            h, w = d.shape[-2:]
            xy = pixel_grid(h, w, d.device)[None]
            xy = xy.clone()
            xy[..., 0] -= d[:, 0]
            diff = (d - sample_pixels(dr, xy, (h, w))).abs()
            bounds = (xy[..., 0] >= 0) & (xy[..., 0] <= w - 1)
            valid = (
                vl[None]
                & bounds[:, None]
                & (sample_pixels(vr[None].float(), xy, (h, w)) > 0.999)
                & torch.isfinite(d)
                & (d > 0.1)
                & (diff < 1)
            )
            ds.append(d)
            gs.append(g)
            cs.append(valid.float() * torch.exp(-diff.nan_to_num(nan=100)))
        return torch.cat(ds), torch.cat(gs), torch.cat(cs)
