import unittest
from types import SimpleNamespace
import torch
from stereohand.backbones import FrozenStereo
from stereohand.slam.ffs_iterations import stereo_forward, validate_iterations


class IterationTests(unittest.TestCase):
    def fixture(self):
        calls = []
        def run(left, right, return_geometry=True, iters=8):
            calls.append((iters, return_geometry))
            d = torch.ones((1, 1, 4, 6))
            g = torch.ones((1, 3, 4, 6)) if return_geometry else None
            return d, g
        model = SimpleNamespace(_run=run, skip_reverse_geometry=True)
        a = torch.rand(2, 3, 4, 6); b = torch.rand_like(a)
        vl = torch.ones(2, 1, 4, 6, dtype=torch.bool); vr = vl.clone()
        return model, (a, b, vl, vr), calls

    def test_equal_iterations_match_original(self):
        model, args, calls = self.fixture()
        expected = FrozenStereo.forward(model, *args)
        actual = stereo_forward(model, *args, forward_iters=8, reverse_iters=8)
        for x, y in zip(expected, actual):
            self.assertTrue(torch.equal(x, y))

    def test_asymmetric_dispatch(self):
        model, args, calls = self.fixture()
        stereo_forward(model, *args, forward_iters=4, reverse_iters=2)
        self.assertEqual(calls, [(4, True), (2, False), (4, True), (2, False)])

    def test_zero_reverse_preserves_geometry_and_validity_checks(self):
        model, args, calls = self.fixture()
        args[2][0, :, 1, 2] = False
        args[3][1, :, 2, 2] = False
        d, g, c = stereo_forward(model, *args, forward_iters=8, reverse_iters=0)
        self.assertEqual(calls, [(8, True), (8, True)])
        self.assertFalse(c[..., 0].any())
        self.assertEqual(c[0, 0, 1, 2], 0)
        self.assertEqual(c[1, 0, 2, 3], 0)
        self.assertEqual(c[0, 0, 0, 1], 1)
        self.assertTrue(torch.isfinite(c).all())

    def test_invalid_iterations(self):
        for f, r in ((0, 0), (8, -1), (4.0, 2), (True, 4)):
            with self.assertRaises(ValueError):
                validate_iterations(f, r)


if __name__ == '__main__':
    unittest.main()
