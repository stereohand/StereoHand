"""Keep native left sampling, reject unsynchronized clips within dataset retry."""

import numpy as np
from collections import OrderedDict
from infinihand.training.data.datasets.unified_hand_dataset import UnifiedHandDataset
from .genhumanego import load_pair


class GenHumanEgoDataset(UnifiedHandDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pair_cache = OrderedDict()
        self._pair_specs = {s["name"]: s for s in self.cfg["scenes"]}

    def _ensure_scene_loaded(self, scene):
        scene = super()._ensure_scene_loaded(scene)
        name = scene["scene_name"]
        if name not in self._pair_cache:
            left, right, indices = load_pair(self._pair_specs[name])
            # Ensure the supervision read and the receipt-verified read refer to the same frames.
            import copy

            actual = copy.deepcopy(scene["metadata"])
            for f in actual["frames"]:
                for hand in f["hands"].values():
                    hand.pop("in_image", None)
            expected = copy.deepcopy(left)
            for f in expected["frames"]:
                for hand in f["hands"].values():
                    hand.pop("in_image", None)
            if actual != expected:
                raise ValueError("Stale left metadata or supervision")
            self._pair_cache[name] = indices
            if len(self._pair_cache) > 8:
                self._pair_cache.popitem(last=False)
        self._pair_cache.move_to_end(name)
        scene["stereo_pair_indices"] = self._pair_cache[name]
        return scene

    def _sample_valid_ids(self, scene, num_views, ids, explicit_scene):
        scene = self._ensure_scene_loaded(scene)
        attempts = 1 if ids is not None and explicit_scene else self.hand_sampling_attempts
        for _ in range(attempts):
            sampled = super()._sample_valid_ids(scene, num_views, ids, explicit_scene)
            if (scene["stereo_pair_indices"][sampled] >= 0).all():
                return sampled
        raise ValueError("No synchronized stereo window satisfying unchanged hand-valid criteria")

    def _get_doss_data(self, scene, ids):
        scene = self._ensure_scene_loaded(scene)
        if (scene["stereo_pair_indices"][np.asarray(ids, dtype=np.int64)] < 0).any():
            raise ValueError(
                "Unsynchronized stereo clip; retry sampling without changing hand-valid labels"
            )
        return super()._get_doss_data(scene, ids)
