"""Frozen observation gates; runtime disables hand filtering explicitly."""

BASE = dict(
    hand=True,
    dilation=True,
    depth=True,
    support=True,
    cosine=True,
    cycle=True,
    stereo=True,
    motion=0.6,
    C=None,
    Q=None,
    FFS=None,
    cosine_weight=True,
    huber=True,
)
# One bit per independently recoverable observation-level eligibility mask.
BITS = {"hand": 1, "dilation": 2, "depth": 4, "support": 8, "cosine": 16, "cycle": 32}


def base_keep(flags, spec):
    import torch

    keep = torch.ones(len(flags), dtype=torch.bool, device=flags.device)
    if spec["hand"]:
        bit = BITS["dilation" if spec["dilation"] else "hand"]
        keep &= (flags & bit) != 0
    for key in ("depth", "support", "cosine", "cycle"):
        if spec[key]:
            keep &= (flags & BITS[key]) != 0
    return keep


def gate_key(spec):
    return "".join(
        str(int(spec[k])) for k in ("hand", "dilation", "depth", "support", "cosine", "cycle")
    )
