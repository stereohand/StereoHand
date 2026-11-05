"""CPU loop microbenchmarks with an exact frozen-reference correctness gate.

Run from the candidate root: python scripts/benchmark_loop.py --output reports/loop.json
This measures retrieval/verification, not SALAD/Pi3 inference or full SLAM.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
# Keep small 3-column matrix products from spawning a full BLAS thread team.
# These settings apply only to this benchmark process, before NumPy is loaded.
for key in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
import cv2
import numpy as np
import torch
from stereohand.slam import loop
from stereohand.slam.dense_rig import Factor
from test_loop_acceleration import reference_module


def dense_geometry(count=100000, outlier_fraction=0.):
    rng = np.random.default_rng(42)
    h, w = 378, 518
    K = np.repeat(np.array([[[440., 0., w/2], [0., 440., h/2], [0., 0., 1.]]]), 4, axis=0)
    E = np.repeat(np.eye(4)[None], 4, axis=0)
    E[1, 0, 3] = E[3, 0, 3] = -.12
    world = np.repeat(np.eye(4)[None], 2, axis=0)
    world[1, :3, :3] = cv2.Rodrigues(np.array([.01, -.04, .02]))[0]
    world[1, :3, 3] = [.15, .03, .05]
    scales = np.log([.65, 1.3, 1.6, .85])
    factors = []
    for s, t in ((0, 2), (1, 3), (2, 0), (3, 1)):
        uv = np.column_stack((rng.uniform(30, w-30, count), rng.uniform(30, h-30, count)))
        z = rng.uniform(1.2, 4., count)
        xyz = np.column_stack(((uv[:, 0]-w/2)/440*z, (uv[:, 1]-h/2)/440*z, z))
        T = E[t] @ np.linalg.inv(world[t//2]) @ world[s//2] @ np.linalg.inv(E[s])
        target = xyz @ T[:3, :3].T + T[:3, 3]
        pixels = target @ K[t].T
        pixels = pixels[:, :2] / pixels[:, 2:]
        keep = (pixels[:, 0] >= 0) & (pixels[:, 0] < w) & (pixels[:, 1] >= 0) & (pixels[:, 1] < h)
        data = np.column_stack((xyz / np.exp(scales[s]), pixels,
                                np.log(target[:, 2] / np.exp(scales[t])), np.ones(count)))
        data = torch.tensor(data[keep], dtype=torch.float32)
        data[:int(len(data) * outlier_fraction), 3] += 30.
        factors.append(Factor(s, t, data))
    return factors, torch.tensor(K), torch.tensor(E), torch.tensor(scales), (h, w)


def run(args):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    ref = reference_module()
    results = dict(date='2026-11-05', protocol='CPU paired microbenchmark; synthetic deterministic inputs',
                   machine=platform.platform(), python=platform.python_version(),
                   torch=torch.__version__, numpy=np.__version__, opencv=cv2.__version__,
                   cpu_threads=1,
                   repeats=args.repeats, retrieval=[], verification=[], full_scene_evaluated=False)
    rng = np.random.default_rng(108)
    config = loop.LoopConfig()
    for size in (75, 1000, 5000):
        matrix = rng.normal(size=(size, 8448)).astype(np.float32)
        matrix /= np.linalg.norm(matrix, axis=1)[:, None]
        slow, fast = ref.LeftDatabase(config), loop.LeftDatabase(config)
        slow.ids = list(range(size))
        slow.descriptors = list(matrix)
        fast.ids = list(range(size))
        fast._vectors = np.empty((size + args.repeats + 4, 8448), dtype=np.float32)
        fast._vectors[:size] = matrix
        fast._scratch = np.empty((124, 8448), dtype=np.float32)
        timings = {'reference': [], 'accelerated': []}
        for i in range(args.repeats + 2):
            query = rng.normal(size=8448).astype(np.float32)
            answers = {}
            methods = [('reference', slow), ('accelerated', fast)]
            if i % 2:
                methods.reverse()
            for name, db in methods:
                t = time.perf_counter()
                answers[name] = db.update(size+i, query, {1, 7, 11})
                elapsed = time.perf_counter() - t
                if i >= 2:
                    timings[name].append(elapsed)
            assert answers['reference'] == answers['accelerated'], (size, i)
        a, b = [statistics.median(timings[k]) for k in ('reference', 'accelerated')]
        results['retrieval'].append(dict(history=size, dimensions=8448, topk=3,
            reference_ms=a*1000, accelerated_ms=b*1000, speedup=a/b,
            candidates_and_distances_exact=True, seconds=timings))
    for count, fraction in ((25000, 0.), (100000, 0.), (100000, .2), (100000, .75)):
        factors, K, E, scale, hw = dense_geometry(count, fraction)
        timings = {'reference': [], 'accelerated': []}
        for i in range(args.repeats + 2):
            outputs = {}
            methods = [('reference', ref.verify_pair), ('accelerated', loop.verify_pair)]
            if i % 2:
                methods.reverse()
            for name, fn in methods:
                t = time.perf_counter()
                outputs[name] = fn(factors, K, E, scale, hw, config)
                elapsed = time.perf_counter() - t
                if i >= 2:
                    timings[name].append(elapsed)
            fa, ra = outputs['reference']
            fb, rb = outputs['accelerated']
            assert ra == rb, (count, fraction, ra, rb)
            assert len(fa) == len(fb) and all(torch.equal(a.data, b.data) for a, b in zip(fa, fb))
        a, b = [statistics.median(timings[k]) for k in ('reference', 'accelerated')]
        results['verification'].append(dict(input_points_per_direction=[len(f.data) for f in factors],
            outlier_fraction=fraction, accepted=ra['accepted'], reason=ra['reason'],
            reference_ms=a*1000, accelerated_ms=b*1000, speedup=a/b,
            receipt_and_factors_exact=True, seconds=timings))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps({k:v for k,v in results.items() if k in ('retrieval','verification')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='reports/loop_benchmark.json')
    parser.add_argument('--repeats', type=int, default=9)
    run(parser.parse_args())
