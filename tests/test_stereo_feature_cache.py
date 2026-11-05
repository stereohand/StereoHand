import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from stereohand.slam.stereo_feature_cache import StereoFeatureCache


class FakeStereo(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.iters = 8
        self.model = SimpleNamespace(args=SimpleNamespace(max_disp=192))
        self.eval()


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeStereo()
        self.calls = []
        def compute(stereo, left, right, kl, kr, transform, support):
            self.calls.append(len(left))
            return {'x': left + right + kl + kr + transform + (support if support is not None else 0)}
        self.patch = patch('stereohand.slam.stereo_feature_cache.stereo_features', compute)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.cache = StereoFeatureCache(1)

    def run_ids(self, ids, offset=0):
        x = torch.tensor(ids, dtype=torch.float32).reshape(-1, 1)
        return self.cache(self.model, x, x+1+offset, x+2, x+3, x+4, x+5)['x']

    def test_overlap_reorder_duplicates_and_output_mutation(self):
        self.run_ids([1, 2, 3]).zero_()
        actual = self.run_ids([3, 2, 4, 3])
        self.assertTrue(torch.equal(actual[:, 0], torch.tensor([33., 27., 39., 33.])))
        self.assertEqual(self.calls, [3, 1])
        self.assertEqual(self.cache.stats()['hits'], 3)

    def test_content_change(self):
        self.run_ids([1, 2])
        self.run_ids([1, 2], offset=1)
        self.assertEqual(self.calls, [2, 2])

    def test_calibration_support_and_dtype_keys(self):
        x = torch.ones(1, 2)
        self.cache(self.model, x, x, x, x, x, None)
        for changed in range(6):
            inputs = [x.clone() for _ in range(6)]
            inputs[changed] += 1
            self.cache(self.model, *inputs)
        self.assertEqual(len(self.calls), 7)
        self.cache(self.model, *(x.double() for _ in range(6)))
        self.assertEqual(len(self.calls), 8)

    def test_parameter_and_iters_invalidate(self):
        self.run_ids([1])
        with torch.no_grad():
            self.model.weight.add_(1)
        self.run_ids([1])
        self.model.iters = 4
        self.run_ids([1])
        self.assertEqual(self.cache.invalidations, 2)
        self.assertEqual(self.calls, [1, 1, 1])

    def test_lru_bound_and_storage_size(self):
        self.cache = StereoFeatureCache(8/1024**2)
        self.run_ids([1, 2, 3])
        self.assertEqual(self.cache.bytes, 8)
        self.assertEqual(self.cache.evictions, 1)
        self.run_ids([2, 4])
        self.assertEqual(self.cache.hits, 1)
        self.assertLessEqual(self.cache.bytes, self.cache.limit)
        for row in self.cache.entries.values():
            self.assertEqual(row['x'].untyped_storage().nbytes(), 4)

    def test_disabled_oversize_clear_and_invalid_size(self):
        for budget in (0, 1/1024**2):
            self.cache = StereoFeatureCache(budget)
            self.run_ids([1, 2])
            self.run_ids([1, 2])
            self.assertEqual(len(self.cache.entries), 0)
        self.cache = StereoFeatureCache(1)
        self.run_ids([1])
        self.cache.clear()
        self.assertEqual(self.cache.bytes, 0)
        for size in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                StereoFeatureCache(size)


if __name__ == '__main__':
    unittest.main()
