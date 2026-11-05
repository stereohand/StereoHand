"""Real-image inference equivalence and warmed, synchronized single-GPU timing."""
import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereohand.cli import load_config, make_sequence
from stereohand.slam.shared_heads import SharedHeads


def tensors(value, prefix=''):
    if torch.is_tensor(value):
        yield prefix, value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from tensors(child, prefix+'/'+str(key))
    elif isinstance(value, (list, tuple)):
        for i, child in enumerate(value):
            yield from tensors(child, prefix+'/'+str(i))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--repeats', type=int, default=3)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    c = load_config(a.config)
    torch.set_num_threads(4)
    torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = SharedHeads(c['model'])
    original = Path(__file__).resolve().parents[1]/'tests/reference_tracking/shared_heads.py'
    spec = importlib.util.spec_from_file_location('stereohand.slam.reference_shared_heads', original)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sequence = make_sequence(c['sequence'])
    cases = [([*range(16)], True), ([0, 4, 8, *range(16, 29)], True),
             ([0, 8, 16, 20], False), ([8, 20, 28, *range(29, 42)], True),
             ([1, 3, 5, 7, 9, 11, 13, 15], True)]
    batches = [{k: v.cuda() if torch.is_tensor(v) else v for k, v in sequence.batch(ids).items()}
               for ids, _ in cases]
    modes = {'reference': {}, 'cleanup': {'skip_reverse_geometry': True, 'reuse_tap_alignment': True},
             'cache': {'skip_reverse_geometry': True, 'reuse_tap_alignment': True, 'stereo_cache_mib': 512}}
    report = {'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'cases': cases,
              'repeats': a.repeats, 'equivalence': {}, 'timings': {}, 'reference_source': str(original)}
    model.configure_tracking_acceleration({})
    # Warm all tensor shapes/branches before comparing steady-state latency.
    for batch, (_, mano) in zip(batches, cases):
        prediction = mod.SharedHeads.infer(model, batch, include_mano=mano)
        del prediction
    torch.cuda.synchronize()
    for mode, opts in modes.items():
        model.configure_tracking_acceleration(opts)
        forward = mod.SharedHeads.infer if mode == 'reference' else SharedHeads.infer
        rows = []
        for i, (batch, (_, mano)) in enumerate(zip(batches, cases)):
            prediction = forward(model, batch, include_mano=mano)
            values = {k: v.detach().cpu() for k, v in tensors(prediction)}
            del prediction
            if mode == 'reference':
                torch.save(values, out/f'reference_{i}.pt')
            else:
                ref = torch.load(out/f'reference_{i}.pt', weights_only=True, map_location='cpu')
                diffs = [k for k in set(ref)|set(values) if k not in ref or k not in values or
                         ref[k].dtype != values[k].dtype or not torch.equal(ref[k], values[k])]
                rows.append({'case': i, 'tensors': len(values), 'mismatches': sorted(diffs)})
                if diffs:
                    (out/'FAILURE.json').write_text(json.dumps({'mode': mode, 'rows': rows}, indent=2))
                    raise AssertionError(f'{mode} case {i}: {diffs}')
                del ref
            del values
        report['equivalence'][mode] = rows
    # Alternate mode order to reduce thermal/order bias. Each trial starts with
    # an empty stereo cache; only naturally repeated frames can hit.
    for trial in range(a.repeats):
        for mode in (list(modes) if trial % 2 == 0 else list(reversed(modes))):
            model.configure_tracking_acceleration(modes[mode])
            forward = mod.SharedHeads.infer if mode == 'reference' else SharedHeads.infer
            torch.cuda.reset_peak_memory_stats()
            times = []
            for batch, (_, mano) in zip(batches, cases):
                torch.cuda.synchronize()
                begin = time.perf_counter()
                prediction = forward(model, batch, include_mano=mano)
                torch.cuda.synchronize()
                times.append(time.perf_counter()-begin)
                del prediction
            row = {'seconds': times, 'total_seconds': sum(times),
                   'tracking_seconds': sum(t for t, (_, mano) in zip(times, cases) if mano),
                   'loop_seconds': sum(t for t, (_, mano) in zip(times, cases) if not mano),
                   'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
                   'cache': model.tracking_acceleration_stats()}
            report['timings'].setdefault(mode, []).append(row)
            print('TRIAL', mode, trial, json.dumps(row), flush=True)
    report['median'] = {mode: {key: statistics.median(row[key] for row in rows)
                              for key in ('total_seconds', 'tracking_seconds', 'loop_seconds', 'peak_gpu_bytes')}
                        for mode, rows in report['timings'].items()}
    report['complete'] = True
    (out/'RESULT.json').write_text(json.dumps(report, indent=2))
    print('TRACKING_VALIDATED', json.dumps(report['median']), flush=True)


if __name__ == '__main__':
    main()
