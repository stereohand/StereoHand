"""Normalize dataset-specific MANO layout before a sample becomes a batch."""

from __future__ import annotations

import numpy as np


MANO21_CONNECTIVITY = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


def canonicalize_mano_joints(dataset_name: str, joints: np.ndarray | None) -> np.ndarray | None:
    """Return camera-space joints in canonical MANO-21 index order."""
    if joints is None:
        return None
    return np.asarray(joints, dtype=np.float32)


def validate_public_mano_contract(
    dataset_name: str,
    joints: np.ndarray | None,
    vertices: np.ndarray | None,
) -> None:
    """Fail inside the loader rather than emitting a malformed batch."""
    if joints is not None and np.asarray(joints).shape[-2:] != (21, 3):
        raise ValueError(f"{dataset_name}: public MANO joints must end in [21, 3]")
    if vertices is not None and np.asarray(vertices).shape[-2:] != (778, 3):
        raise ValueError(f"{dataset_name}: public MANO vertices must end in [778, 3]")
