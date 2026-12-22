import math
import torch
from torch import nn
from torch.nn import functional as F


class StereoInjection(nn.Module):
    """Align Pi3X right to left first; bilateral Pi3X Q attends local stereo K/V."""

    def __init__(self, pi_channels=2048, stereo_channels=128, width=256, heads=8):
        super().__init__()
        assert width % heads == 0
        self.heads = heads
        self.width = width
        self.norm = nn.GroupNorm(1, pi_channels)
        self.reduce = nn.Conv2d(pi_channels, width, 1)
        self.bilateral = nn.Sequential(
            nn.Conv2d(width * 2, width, 1), nn.GELU(), nn.Conv2d(width, width, 1)
        )
        self.q = nn.Conv2d(width, width, 1)
        self.kv = nn.Conv2d(stereo_channels, width * 2, 1)
        self.out = nn.Conv2d(width, pi_channels, 1)
        self.gate = nn.Parameter(torch.tensor(-2.0))
        nn.init.normal_(self.out.weight, std=1e-3)
        nn.init.zeros_(self.out.bias)

    def forward(self, left, right_aligned, geometry, confidence):
        # FP32 outside frozen feature extractors. confidence is detached geometric reliability.
        left = left.float()
        confidence = confidence.detach().float().clamp(0, 1)
        l = self.reduce(self.norm(left))
        r = self.reduce(self.norm(right_aligned.float()))
        bi = l + confidence * self.bilateral(torch.cat((l, r), 1))
        b, c, h, w = bi.shape
        dim = c // self.heads
        q = self.q(bi).reshape(b, self.heads, dim, 1, h * w)
        k, v = self.kv(geometry.float()).chunk(2, 1)
        k = F.unfold(k, 3, padding=1).reshape(b, self.heads, dim, 9, h * w)
        v = F.unfold(v, 3, padding=1).reshape(b, self.heads, dim, 9, h * w)
        valid = F.unfold((confidence > 0).float(), 3, padding=1).reshape(b, 1, 9, h * w) > 0
        score = (q * k).sum(2) / math.sqrt(dim)
        score = score.masked_fill(~valid, -1e4)
        a = score.softmax(2) * valid
        a = a / a.sum(2, keepdim=True).clamp_min(1e-8)
        att = (a.unsqueeze(2) * v).sum(3).reshape(b, c, h, w)
        # bi residual ensures direct use of aligned right Pi3X features, even with weak stereo KV.
        return left + confidence * torch.sigmoid(self.gate) * self.out(bi + att)
