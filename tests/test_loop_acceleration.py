"""Compare the accelerated path against the frozen pre-change implementation."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

from stereohand.slam import loop
from stereohand.slam.dense_rig import Factor
from test_loop import geometry


def reference_module():
    name = 'stereohand.slam._loop_frozen_reference'
    if name not in sys.modules:
        path = Path(__file__).resolve().parent / 'reference/loop_reference.py'
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


class RetrievalEquivalence(unittest.TestCase):
    def test_history_growth_exclusions_ties_and_scores_are_exact(self):
        rng = np.random.default_rng(6)
        for dimension in (7, 64, 8448):
            for k in (1, 3, 15):
                config = loop.LoopConfig(topk=k, exclude_recent=5)
                fast = loop.LeftDatabase(config)
                slow = reference_module().LeftDatabase(config)
                common = rng.normal(size=dimension).astype(np.float32)
                for j in range(140):
                    vector = common if j % 3 == 0 else rng.normal(size=dimension).astype(np.float32)
                    blocked = set(range(0, 3*j, 7)) if j % 2 else set()
                    a = fast.update(3*j, vector, blocked)
                    b = slow.update(3*j, vector, blocked)
                    self.assertEqual(a, b, (dimension, k, j))
                np.testing.assert_array_equal(fast.descriptors, np.stack(slow.descriptors))

    def test_all_equal_boundary_ties_choose_earliest_unblocked(self):
        config = loop.LoopConfig(topk=3, exclude_recent=1)
        fast = loop.LeftDatabase(config)
        for i in range(20):
            fast.update(i, [1., 0.])
        self.assertEqual([r['frame'] for r in fast.update(20, [1., 0.], {0, 2})], [1, 3, 4])

    def test_invalid_update_does_not_mutate_history(self):
        db = loop.LeftDatabase(loop.LoopConfig())
        db.update(0, [1., 2.])
        before = db.descriptors.copy()
        for vector in ([0., 0.], [np.nan, 1.], [np.inf, 1.], [1., 2., 3.]):
            with self.assertRaises(ValueError):
                db.update(1, vector)
            self.assertEqual(db.ids, [0])
            np.testing.assert_array_equal(db.descriptors, before)
        vector = np.array([3., 4.], dtype=np.float32)
        db.update(1, vector)
        vector[:] = 0
        np.testing.assert_array_equal(db.descriptors[1], np.array([.6, .8], dtype=np.float32))


class VerificationEquivalence(unittest.TestCase):
    def test_coverage_keys_match_original_for_boundaries_and_duplicates(self):
        rng = np.random.default_rng(27)
        cases = [np.empty((0, 2)), rng.uniform(-200, 600, (20000, 2)),
                 np.array([[.5, 1.5], [1.5, .5], [-.5, -1.5], [-1.5, -.5], [0, 0], [0, 0]]),
                 np.array([[-2**31, 0], [0, -2**31], [2**31-1, 0]]),
                 np.array([[2**32, 0], [0, 0], [0, 2**32], [-2**40, 0]])]
        for pixels in cases:
            expected = len(np.unique(np.rint(pixels).astype(np.int64), axis=0))
            self.assertEqual(loop._unique_pixel_count(pixels), expected)

    def test_factors_and_receipts_match_with_outliers_scale_errors_and_missing_eyes(self):
        for kind in ('clean', 'outliers', 'random', 'scale', 'missing', 'duplicates', 'nonfinite'):
            factors, K, E, scales = geometry()
            if kind == 'outliers':
                for f in factors:
                    f.data[:200, 3] += 30.
            elif kind == 'random':
                perm = np.random.default_rng(3).permutation(len(factors[0].data))
                factors[0].data[:, 3:5] = factors[0].data[perm, 3:5]
            elif kind == 'scale':
                scales = torch.zeros_like(scales)
            elif kind == 'missing':
                factors = factors[:-1]
            elif kind == 'duplicates':
                factors = [Factor(f.source, f.target, f.data[:1].repeat(2500, 1)) for f in factors]
            elif kind == 'nonfinite':
                factors[0].data[0, 3] = float('nan')
            config = loop.LoopConfig()
            expected, rec0 = reference_module().verify_pair(factors, K, E, scales, (96, 128), config)
            actual, rec1 = loop.verify_pair(factors, K, E, scales, (96, 128), config)
            self.assertEqual(rec0, rec1, kind)
            self.assertEqual(len(expected), len(actual), kind)
            for a, b in zip(expected, actual):
                self.assertEqual((a.source, a.target), (b.source, b.target))
                self.assertTrue(torch.equal(a.data, b.data), kind)


if __name__ == '__main__':
    unittest.main()
