"""Fixed-query speed and candidate changes, plus exact control/edge fixtures."""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch
import torch.nn.functional as F

from ablate_matching_schedule import SCHEDULES, description, extension, schedule
from stereohand.slam import factor_search


def bench(fn):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter()-start)/3)
    return statistics.median(samples)


def reference_pixel(target, query, center, radius, dilation):
    """Readable scalar half reference, used only for exactly representable fixtures."""
    h, w, c = target.shape
    u0, v0 = center
    maximum, best = -float('inf'), (u0-radius, v0-radius)
    for d in range(dilation, 0, -1):
        for v in range(v0-radius*d, v0+radius*d+1, d):
            for u in range(u0-radius*d, u0+radius*d+1, d):
                if 0 <= u < w and 0 <= v < h:
                    score = torch.zeros((), dtype=torch.float16)
                    for k in range(c):
                        score += query[k]*target[v, u, k]
                    if float(score) > maximum:
                        maximum, best = float(score), (u, v)
        u0, v0 = best
    return best


def fixtures(cases=SCHEDULES):
    native = extension()
    checks = []
    for radius, dilation in cases:
        for kind in ('negative', 'ties', 'coarse_to_fine'):
            target = torch.zeros(43, 45, 2, dtype=torch.float16)
            target[:, :, 0] = -1 if kind == 'negative' else 0
            if kind == 'ties':
                target[:, :, 0] = 1
            if kind == 'coarse_to_fine':
                target[20, 20, 0], target[21, 21, 0] = .5, 1.
            query = torch.tensor([1., 0.], dtype=torch.float16)
            # Keep the positive peak reachable, including zero-radius sampling.
            offset = min(radius, 3)
            center = (21-offset, 21-offset)
            centers = [center, (0, 0), (44, 42), (-100, -100)]*5
            centers = centers[:17]  # Non-multiple of either supported block size.
            expected = torch.tensor([reference_pixel(target, query, x, radius, dilation) for x in centers])
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                actual = native.refine_matches(target.cuda()[None], query.cuda()[None, None].expand(1, 17, 2).contiguous(),
                                               torch.tensor([centers], device='cuda'), radius, dilation, 128)[0][0]
            stream.synchronize()
            assert torch.equal(actual.cpu(), expected), (radius, dilation, kind)
            if kind == 'coarse_to_fine':
                assert actual[0].tolist() == [21, 21]  # Odd location needs the final d=1 pass.
            checks.append(dict(radius=radius, dilation=dilation, kind=kind, exact=True))
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--captures', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cases', nargs='+', help='Subset such as 12:1 4:1 3:1 2:1')
    a = p.parse_args()
    cases = tuple(tuple(map(int, x.split(':'))) for x in a.cases) if a.cases else SCHEDULES
    if not cases or any(x not in SCHEDULES for x in cases):
        raise ValueError('Unknown schedule')
    torch.set_num_threads(4)
    factor_search.warmup()
    report = dict(complete=True, gpu=torch.cuda.get_device_name(), fixtures=fixtures(cases), rows=[],
                  timing='Warm median of five groups of three complete search calls; identical captured queries',
                  note='Coordinate/gate changes are relative to 12/1, not matching accuracy against GT')
    paths = sorted(a.captures.glob('*.pt'))
    if not paths:
        raise ValueError('No captures found')
    for path in paths:
        data = torch.load(path, map_location='cuda', weights_only=False)
        args = tuple(data[k] for k in ('source', 'target', 'uv', 'pred'))
        control = factor_search.search(*args)
        for radius, dilation in cases:
            with schedule(radius, dilation):
                out = factor_search.search(*args)
                seconds = bench(lambda: factor_search.search(*args))
                zero_cycle_max = None
                if radius == 0:
                    back = factor_search.search(args[1], F.normalize(args[0].float(), dim=-1).contiguous(),
                                                out[0], args[2])[0]
                    zero_cycle_max = float(torch.linalg.vector_norm(back-args[2], dim=-1).max())
            row = description(radius, dilation)
            row.update(capture=path.name, queries=len(args[2]), seconds=seconds,
                       coordinate_changes=int((out[0] != control[0]).any(-1).sum()),
                       cosine_gate_changes=int(((out[1] >= .65) != (control[1] >= .65)).sum()),
                       selected_score_finite=int(torch.isfinite(out[1]).sum()),
                       scores_exact=bool(torch.equal(out[1], control[1])))
            if (radius, dilation) == (12, 1):
                assert row['coordinate_changes'] == 0 and row['scores_exact']
            if radius == 0:
                expected = torch.nan_to_num(args[3], nan=-100000., posinf=-100000., neginf=-100000.).round()
                row['zero_radius_is_rounded_projection'] = bool(torch.equal(out[0], expected))
                row['zero_radius_reverse_cycle_max_px'] = zero_cycle_max
                assert row['zero_radius_is_rounded_projection']
                assert zero_cycle_max == 0.
            report['rows'].append(row)
            print(json.dumps(row), flush=True)
    a.output.write_text(json.dumps(report, indent=2))
    print('SCHEDULE_VALIDATION_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
