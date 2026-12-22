"""Scoped inference precision for the WiLoR hand-image encoder."""

import torch


class HandEncoderPrecision:
    def __init__(self, provider, precision="fp32"):
        if precision not in ("fp32", "bf16"):
            raise ValueError("hand_encoder_precision must be fp32 or bf16")
        self.provider = provider
        self.precision = precision
        self.calls = 0
        self.original = None
        if precision == "bf16":
            self.original = provider.encode_crops
            provider.encode_crops = self.forward

    def forward(self, crops):
        if self.provider.training or torch.is_grad_enabled():
            raise RuntimeError("BF16 hand encoder requires eval mode and no_grad/inference_mode")
        if not crops.is_cuda or not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 hand encoder requires a BF16-capable CUDA device")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            features = self.original(crops)
        self.calls += 1
        # Hand feature fusion, MANO regression and geometry retain FP32 inputs.
        return features.float()

    def close(self):
        if self.original is not None:
            self.provider.encode_crops = self.original
            self.original = None

    def stats(self):
        return dict(precision=self.precision, calls=self.calls)
