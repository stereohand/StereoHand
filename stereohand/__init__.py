"""StereoHand: calibrated stereo fusion with unchanged InfiniHand heads."""

from pathlib import Path
import sys

_VENDOR = Path(__file__).resolve().parents[1] / "vendor"
if str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))
