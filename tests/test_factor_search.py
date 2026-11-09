"""Check dispatch, negative/tied windows, FP32 gates and CUDA stream ordering."""
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from stereohand.slam import factor_search
from stereohand.slam.fast_matching import prepare, search as reference
from stereohand.slam.matching import sample


class DispatchTests(unittest.TestCase):
    def test_invalid_backend_and_radius(self):
        a = torch.empty(0)
        with self.assertRaises(ValueError):
            factor_search.search(a, a, a, a, backend='typo')
        with self.assertRaises(ValueError):
            factor_search.search(a, a, a, a, radius=4)

    def test_reference_gap_and_radius_are_preserved(self):
        torch.manual_seed(4)
        s = torch.randn(8, 9, 5)
        t = prepare(torch.randn_like(s))
        uv = torch.tensor([[3., 4.], [0., 0.]])
        with patch.object(factor_search, 'extension', side_effect=AssertionError('unexpected CUDA build')):
            out = factor_search.search(s, t, uv, uv, 4, backend='torch')
        for a, b in zip(out, reference(s, t, uv, uv, 4, 'torch')):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertIsNotNone(out[2])


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class CudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        factor_search.warmup()

    def test_negative_ties_boundaries_and_nonmultiple_block(self):
        for backend in ('mast3r_fp16', 'mast3r_fp32'):
            for sign in (-1., 1.):
                s = torch.ones(29, 31, 24, device='cuda')
                t = prepare(torch.full_like(s, sign))
                uv = torch.tensor([[0., 0.], [10.5, 15.5], [30., 28.]], device='cuda').repeat(6, 1)[:17]
                pred = torch.tensor([[0., 0.], [30., 28.], [-100., -100.]], device='cuda').repeat(6, 1)[:17]
                out = factor_search.search(s, t, uv, pred, backend=backend)
                ref = reference(s, t, uv, pred, 12, 'torch')
                torch.testing.assert_close(out[0], ref[0], rtol=0, atol=0)
                torch.testing.assert_close(out[1], ref[1], rtol=0, atol=0)
                self.assertIsNone(out[2])

    def test_random_fp32_gate_on_nondefault_stream(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            torch.manual_seed(17)
            s = torch.randn(29, 31, 24, device='cuda')
            t = prepare(torch.randn_like(s))
            uv = torch.rand(129, 2, device='cuda')*torch.tensor([30., 28.], device='cuda')
            query = F.normalize(sample(s, uv), dim=-1)
            for backend in ('mast3r_fp16', 'mast3r_fp32'):
                xy, score, gap = factor_search.search(s, t, uv, uv, backend=backend)
                points = xy.long()
                expected = (t[points[:, 1], points[:, 0]]*query).sum(-1)
                torch.testing.assert_close(score, expected, rtol=0, atol=0)
                self.assertIsNone(gap)
        stream.synchronize()

    def test_empty_queries_and_bad_inputs(self):
        s = torch.ones(4, 5, 24, device='cuda')
        t = prepare(s)
        uv = torch.empty(0, 2, device='cuda')
        xy, score, gap = factor_search.search(s, t, uv, uv)
        self.assertEqual(xy.shape, (0, 2))
        self.assertEqual(score.shape, (0,))
        self.assertIsNone(gap)
        with self.assertRaises(ValueError):
            factor_search.search(s, t.half(), uv, uv)


if __name__ == '__main__':
    unittest.main()
