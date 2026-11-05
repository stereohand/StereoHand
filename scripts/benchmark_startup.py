"""Fresh-process startup timing and exact parameter/buffer/forward comparison."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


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
    from stereohand.cli import load_config, make_sequence
    from stereohand.slam.shared_heads import SharedHeads
    from stereohand.slam.startup_cache import fingerprint
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--reference', help='Compare against a captured reference directory')
    p.add_argument('--capture', action='store_true')
    p.add_argument('--timing-only', action='store_true')
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    c = load_config(a.config)
    torch.set_num_threads(4)
    torch.manual_seed(123)
    np.random.seed(123)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.synchronize()
    start = time.perf_counter()
    model = SharedHeads(c['model'])
    torch.cuda.synchronize()
    report = {'seconds': time.perf_counter()-start, 'stages': model.startup_timings,
              'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__}
    print('STARTUP', json.dumps(report), flush=True)
    if not a.timing_only:
        state = fingerprint(model)
        (out/'tensors.json').write_text(json.dumps(state))
        if a.reference:
            original = json.loads((Path(a.reference)/'tensors.json').read_text())
            report['parameter_buffer_mismatches'] = sorted(k for k in set(state)|set(original) if state.get(k) != original.get(k))
            if report['parameter_buffer_mismatches']:
                raise AssertionError(report['parameter_buffer_mismatches'][:10])
        report['parameter_and_buffer_tensors'] = len(state)
        sequence = make_sequence(c['sequence'])
        def move(value):
            if torch.is_tensor(value):return value.cuda()
            if isinstance(value, dict):return {k: move(v) for k, v in value.items()}
            return value
        report['forwards'] = {}
        for n, mano in ((16, True), (4, False)):
            name = f'N{n}_mano{int(mano)}'
            data = move(sequence.batch(list(range(min(n, len(sequence))))))
            prediction = model.infer(data, include_mano=mano)
            torch.cuda.synchronize()
            values = {k: v.detach().cpu() for k, v in tensors(prediction)}
            del prediction, data
            if a.capture:
                torch.save(values, out/(name+'.pt'))
            if a.reference:
                original = torch.load(Path(a.reference)/(name+'.pt'), map_location='cpu', weights_only=True)
                differences = []
                for key in sorted(set(values)|set(original)):
                    if key not in values or key not in original or values[key].shape != original[key].shape or values[key].dtype != original[key].dtype or not torch.equal(values[key], original[key]):
                        differences.append(key)
                report['forwards'][name] = {'tensors': len(values), 'mismatches': differences}
                if differences:
                    raise AssertionError(differences)
                del original
            del values
            gc.collect()
    report['complete'] = True
    (out/'RESULT.json').write_text(json.dumps(report, indent=2))
    print('STARTUP_VALIDATED', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
