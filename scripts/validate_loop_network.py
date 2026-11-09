"""Real-image loop branch and image-encoder cache equivalence checks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereohand.cli import load_config, make_sequence
from stereohand.slam.shared_heads import SharedHeads
from benchmark_tracking import tensors


def digest(pred):
    return {k: hashlib.sha256(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            for k, v in tensors(pred)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True); p.add_argument('--output', required=True)
    a = p.parse_args(); c = load_config(a.config)
    torch.set_num_threads(4); torch.manual_seed(123); torch.backends.cuda.matmul.allow_tf32 = False
    model = SharedHeads(c['model']); options = dict(model.tracking_acceleration)
    seq = make_sequence(c['sequence'])
    cases = [(list(range(16)), True), ([15, 0, 4, 8], False),
             ([0, 4, 8, *range(16, 29)], True), ([28, 0, 4, 8], False)]
    batches = [{k: v.cuda() if torch.is_tensor(v) else v for k, v in seq.batch(ids).items()}
               for ids, _ in cases]
    references = []; report = {'complete': False, 'modes': {}}
    for mode in ('baseline', 'mask', 'encoder', 'all'):
        opts = dict(options, loop_geometry_only=mode in ('mask', 'all'),
                    pi3_encoder_cache_mib=1024 if mode in ('encoder', 'all') else 0)
        model.configure_tracking_acceleration(opts)
        rows = []
        for i, (batch, (_, mano)) in enumerate(zip(batches, cases)):
            pred = model.infer(batch, include_mano=mano, include_mask=mano or not opts['loop_geometry_only'])
            actual = digest(pred); del pred
            if mode == 'baseline': references.append(actual)
            expected = {k: v for k, v in references[i].items()
                        if mano or not opts['loop_geometry_only'] or not k.startswith('/mask/')}
            differences = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
            rows.append(dict(case=i, tensors=len(actual), differences=differences))
        report['modes'][mode] = dict(cases=rows, stats=model.tracking_acceleration_stats())
        Path(a.output).write_text(json.dumps(report, indent=2))
        if any(row['differences'] for row in rows): raise AssertionError((mode, rows))
        print('EXACT', mode, flush=True)
    report['complete'] = True
    Path(a.output).write_text(json.dumps(report, indent=2))


if __name__ == '__main__': main()
