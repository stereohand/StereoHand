"""Optional C++/CUDA integer fusion for keyframe eligibility and occupancy."""

from functools import lru_cache
from pathlib import Path
from .settings import BITS, gate_key


@lru_cache(maxsize=1)
def extension():
    from torch.utils.cpp_extension import load

    return load(
        name="stereohand_coverage_v1",
        sources=[str(Path(__file__).parent / "csrc/coverage.cu")],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


def required_bits(spec):
    bits = 0
    if spec["hand"]:
        bits |= BITS["dilation" if spec["dilation"] else "hand"]
    for name in ("depth", "support", "cosine", "cycle"):
        if spec[name]:
            bits |= BITS[name]
    return bits


def counts(item, source_motion, target_motion, width, spec):
    return extension().coverage(
        item["data"],
        item["source_index"],
        item["flags"],
        item["stereo_gates"][gate_key(spec)],
        source_motion,
        target_motion,
        width,
        required_bits(spec),
    )
