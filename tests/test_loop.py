"""CPU geometry/rejection tests; no checkpoint or GPU is needed."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from stereohand.slam.loop import LeftDatabase, LoopConfig, LoopClosure, optimize_with_loops, verify_pair
from stereohand.slam.dense_rig import Factor


class RetrievalTests(unittest.TestCase):
    def test_recent_neighbors_and_duplicates(self):
        db = LeftDatabase(LoopConfig(topk=3, exclude_recent=2))
        for fid in range(6):
            db.update(fid, [1., fid*.01, 0.])
        result = db.update(6, [1., 0., 0.], blocked={0, 1})
        self.assertEqual([r['frame'] for r in result], [2, 3])
        with self.assertRaises(ValueError):
            db.update(6, [1., 0., 0.])

    def test_empty_candidate_set(self):
        db = LeftDatabase(LoopConfig())
        for fid in range(12):
            self.assertEqual(db.update(fid, [1., .1]), [])
        self.assertEqual(db.update(12, [1., .1]), [])
        self.assertEqual(db.update(13, [1., .1])[0]['frame'], 0)

    def test_bad_descriptors(self):
        for vector in ([0., 0.], [np.nan, 1.], [np.inf, 1.]):
            with self.assertRaises(ValueError):
                LeftDatabase(LoopConfig()).update(0, vector)


def geometry():
    """Two calibrated rigs, distinct eye scales, known nonzero rigid motion."""
    rng = np.random.default_rng(8)
    K = np.repeat(np.array([[[110., 0., 64.], [0., 110., 48.], [0., 0., 1.]]]), 4, axis=0)
    E = np.repeat(np.eye(4)[None], 4, axis=0)
    E[1, 0, 3] = E[3, 0, 3] = -.12
    import cv2
    world = np.repeat(np.eye(4)[None], 2, axis=0)
    world[1, :3, :3] = cv2.Rodrigues(np.array([.01, -.04, .02]))[0]
    world[1, :3, 3] = [.35, .03, .05]
    scales = np.log([.65, 1.3, 1.6, .85])
    factors = []
    for s, t in ((0, 2), (1, 3), (2, 0), (3, 1)):
        uv = np.column_stack((rng.uniform(22, 104, 2500), rng.uniform(14, 80, 2500)))
        depth = rng.uniform(1.2, 4., 2500)
        xyz = np.column_stack(((uv[:, 0]-64)/110*depth, (uv[:, 1]-48)/110*depth, depth))
        transform = E[t]@np.linalg.inv(world[t//2])@world[s//2]@np.linalg.inv(E[s])
        target = xyz@transform[:3, :3].T+transform[:3, 3]
        pixels = target@K[t].T
        pixels = pixels[:, :2]/pixels[:, 2:]
        keep = (pixels[:, 0] >= 0) & (pixels[:, 0] < 128) & (pixels[:, 1] >= 0) & (pixels[:, 1] < 96)
        data = np.column_stack((xyz/np.exp(scales[s]), pixels,
                                np.log(target[:, 2]/np.exp(scales[t])), np.ones(len(xyz))))
        factors.append(Factor(s, t, torch.tensor(data[keep], dtype=torch.float32)))
    return factors, torch.tensor(K), torch.tensor(E), torch.tensor(scales)


class GeometryTests(unittest.TestCase):
    def test_current_eye_scales_are_required(self):
        f, K, E, scales = geometry()
        accepted, rec = verify_pair(f, K, E, scales, (96, 128), LoopConfig())
        self.assertEqual(len(accepted), 4, rec)
        self.assertLess(max(rec['translation_m']), 1e-4)
        bad, rec = verify_pair(f, K, E, torch.zeros_like(scales), (96, 128), LoopConfig())
        self.assertEqual(bad, [])
        self.assertFalse(rec['accepted'])

    def test_random_matches_are_rejected(self):
        f, K, E, scales = geometry()
        rng = np.random.default_rng(3)
        f[0].data[:, 3:5] = f[0].data[rng.permutation(len(f[0].data)), 3:5]
        accepted, rec = verify_pair(f, K, E, scales, (96, 128), LoopConfig())
        self.assertEqual(accepted, [])
        self.assertFalse(rec['accepted'])

    def test_missing_eye_and_nonfinite_are_rejected(self):
        f, K, E, scales = geometry()
        accepted, rec = verify_pair(f[:-1], K, E, scales, (96, 128), LoopConfig())
        self.assertEqual(accepted, [])
        K[0, 0, 0] = float('nan')
        self.assertEqual(verify_pair(f, K, E, scales, (96, 128), LoopConfig())[0], [])

    def test_geometric_outliers_are_removed(self):
        f, K, E, scales = geometry()
        for factor in f:
            factor.data[:200, 3] += 30.
        accepted, rec = verify_pair(f, K, E, scales, (96, 128), LoopConfig())
        self.assertEqual(len(accepted), 4, rec)
        for original, filtered in zip(f, accepted):
            self.assertLess(len(filtered.data), len(original.data))

    def test_duplicate_points_cannot_fake_coverage(self):
        f, K, E, scales = geometry()
        repeated = [Factor(x.source, x.target, x.data[:1].repeat(2500, 1)) for x in f]
        accepted, rec = verify_pair(repeated, K, E, scales, (96, 128), LoopConfig())
        self.assertEqual(accepted, [])
        self.assertFalse(rec['accepted'])


class FakeGraph:
    def __init__(self, accepts):
        self.edges = {'history': None, 'loop': None}
        self.accepts = iter(accepts)
        self.seen = []

    def optimize(self, store):
        self.seen.append(set(self.edges))
        return {'applied': next(self.accepts)}


class TransactionTests(unittest.TestCase):
    def test_reject_restores_history_only_graph(self):
        graph = FakeGraph([False, True])
        rec = optimize_with_loops(graph, None, ['loop'])
        self.assertEqual(graph.seen, [{'history', 'loop'}, {'history'}])
        self.assertTrue(rec['loop_rollback'])
        self.assertTrue(rec['applied'])

    def test_accept_keeps_verified_edges(self):
        graph = FakeGraph([True])
        rec = optimize_with_loops(graph, None, ['loop'])
        self.assertEqual(len(graph.seen), 1)
        self.assertEqual(rec['loop_edges_applied'], 1)
        self.assertIn('loop', graph.edges)

    def test_no_loop_uses_baseline_solver_once(self):
        graph = FakeGraph([True])
        rec = optimize_with_loops(graph, None, [])
        self.assertEqual(len(graph.seen), 1)
        self.assertEqual(rec, {'applied': True})

    def test_exception_removes_loop_edges(self):
        graph = FakeGraph([])
        with self.assertRaises(StopIteration):
            optimize_with_loops(graph, None, ['loop'])
        self.assertEqual(set(graph.edges), {'history'})


class BatchIntegrationTests(unittest.TestCase):
    def test_all_candidates_share_one_call_and_keep_canonical_geometry(self):
        from types import SimpleNamespace
        from stereohand.slam.history_graph import KeyframeGraph
        from stereohand.slam.settings import BASE, gate_key
        import cv2
        h, w = 4, 8
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        uv = torch.stack((x, y), -1).reshape(-1, 2).float()
        points = torch.cat((uv, torch.ones(h*w, 1)*2), -1).reshape(h, w, 3)
        closure = LoopClosure.__new__(LoopClosure)
        closure.config = LoopConfig()
        closure.spec = dict(BASE, hand=False)
        closure.graph = KeyframeGraph(device='cpu')
        ids = [10, 0, 1]
        for fid in ids:
            closure.graph.add_node(fid, torch.eye(3).repeat(2, 1, 1),
                                   torch.eye(4).repeat(2, 1, 1), torch.zeros(2))
        closure.canonical = {fid: (points.repeat(2, 1, 1, 1).clone(), torch.ones(2, h, w, dtype=torch.bool))
                             for fid in ids}
        before = {fid: p.clone() for fid, (p, _) in closure.canonical.items()}
        closure.motion_scores = torch.ones(11, 2, h*w)
        closure.frames = [{'frame_id': i, 'paths': {'image': str(i)}, 'intrinsics': np.eye(3).tolist()}
                          for i in range(11)]
        closure.prefix = '/images'
        closure.matching_backend = 'triton'
        closure._pending = None
        closure.seconds = 0.
        closure.inference_calls = 0
        closure.register = lambda fid, rgb, blocked: [{'frame': 0, 'distance': .1}, {'frame': 1, 'distance': .2}]
        encoded = cv2.imencode('.png', np.zeros((h, w, 3), dtype=np.uint8))[1].tobytes()
        def attach(batch):
            batch['right_support'] = torch.ones(1, len(ids), 1, h, w)
            return batch
        closure.sequence = SimpleNamespace(batch=lambda ids: {'ids':torch.tensor([ids]),'source_frame_ids':torch.tensor([ids]),'right_support':torch.ones(1,len(ids),1,h,w)})
        calls = []
        def infer(batch,include_mano=True):
            self.assertFalse(include_mano)
            calls.append(batch['ids'].tolist())
            return {'image_hw': (h, w), 'provenance': {'observed_decode_calls': 1}}
        def build(stub, pred, confidence, support, fresh, keep_on_device=True, matching_backend=None):
            self.assertEqual(matching_backend, 'triton')
            self.assertFalse(keep_on_device)
            self.assertIsNot(fresh, closure.canonical)
            fresh[999] = 'temporary geometry'
            factors = []
            for pair in stub['factors']:
                raw = torch.cat((torch.full((h*w, 3), -99.), uv, torch.zeros(h*w, 1), torch.ones(h*w, 1)), -1)
                factors.append(dict(pair, data=raw, source_index=torch.arange(h*w),
                                    flags=torch.full((h*w,), 60, dtype=torch.uint8),
                                    stereo_gates={gate_key(closure.spec): torch.ones(h*w, dtype=torch.bool)}))
            return {'factors': factors}
        def verify(factors, *args):
            for factor in factors:
                torch.testing.assert_close(factor.data[:, :3], points.reshape(-1, 3))
                torch.testing.assert_close(factor.data[:, 5], torch.ones(h*w)*np.log(2))
            return factors, {'accepted': True}
        original_ones = torch.ones
        def cpu_ones(*args, **kwargs):
            kwargs.pop('device', None)
            return original_ones(*args, **kwargs)
        with patch.dict(sys.modules, {'stereohand.slam.factors': SimpleNamespace(build_factors=build)}), \
             patch('stereohand.slam.loop.torch.cuda.synchronize'), \
             patch('stereohand.slam.loop.torch.ones', side_effect=cpu_ones), \
             patch('stereohand.slam.loop.verify_pair', side_effect=verify):
            added = closure.propose(10, None, SimpleNamespace(infer=infer), lambda b: b)
        self.assertEqual(calls, [[[10, 0, 1]]])
        self.assertEqual(closure.inference_calls, 1)
        self.assertEqual(len(added), 8)
        self.assertEqual(closure._pending['input_images'], 6)
        self.assertEqual(set(closure.canonical), set(ids))
        for fid, (p, _) in closure.canonical.items():
            torch.testing.assert_close(p, before[fid])

    def test_empty_retrieval_skips_pi3(self):
        from types import SimpleNamespace
        closure = LoopClosure.__new__(LoopClosure)
        closure._pending = None
        closure.graph = SimpleNamespace(edges={})
        closure.register = lambda *args: []
        closure.seconds = 0.
        with patch.dict(sys.modules, {'factors': SimpleNamespace(build_factors=None)}), \
             patch('stereohand.slam.loop.torch.cuda.synchronize'):
            self.assertEqual(closure.propose(10, None, None, None), [])
        self.assertEqual(closure._pending['pi3_calls'], 0)


if __name__ == '__main__':
    unittest.main()
