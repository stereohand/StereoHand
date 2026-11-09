"""Compare integrated search with the previously measured CUDA adapter."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereohand.slam.factor_search import search, warmup


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--captures', type=Path, required=True)
    p.add_argument('--reference-adapter', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    spec = importlib.util.spec_from_file_location('measured_reference', a.reference_adapter)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    warmup()
    paths = sorted(a.captures.glob('*.pt'))
    if not paths:
        raise ValueError('No captured matching inputs found')
    report = {'complete': True, 'gpu': torch.cuda.get_device_name(), 'captures': []}
    for path in paths:
        # Inputs are trusted, locally captured tensors, never a downloaded model.
        data = torch.load(path, map_location='cuda', weights_only=False)
        args = tuple(data[k] for k in ('source', 'target', 'uv', 'pred'))
        for precision, block in (('fp16', 128), ('fp32', 16)):
            original = reference.search(*args, 1, precision, block)
            integrated = search(*args, backend='mast3r_'+precision)
            row = dict(capture=path.name, queries=len(data['uv']), precision=precision,
                       xy_exact=torch.equal(original[0], integrated[0]),
                       score_exact=torch.equal(original[1], integrated[1]),
                       gap_none=original[2] is None and integrated[2] is None)
            report['complete'] &= row['xy_exact'] and row['score_exact'] and row['gap_none']
            report['captures'].append(row)
    a.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report['complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
