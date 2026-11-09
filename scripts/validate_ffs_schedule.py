"""Check configured FFS dispatch against the validated schedule adapter."""
import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereohand.cli import load_config, make_sequence
from stereohand.slam.shared_heads import SharedHeads
from stereohand.slam.ffs_iterations import configure
from benchmark_tracking import tensors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    c = load_config(a.config)
    torch.set_num_threads(4); torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = SharedHeads(c['model'])
    options = dict(model.tracking_acceleration)
    assert options['stereo_forward_iters'] == 8 and options['stereo_reverse_iters'] == 4
    seq = make_sequence(c['sequence'])
    batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in seq.batch(list(range(16))).items()}
    actual = dict(tensors(model.infer(batch)))
    stats = model.tracking_acceleration_stats()
    graph = stats['cuda']['graphs']['ffs']
    assert graph['calls_by_iterations'] == {8: 16, 4: 16} and graph['fallbacks'] == 0
    configure(model, 8, 4)
    expected = dict(tensors(model.infer(batch)))
    assert actual.keys() == expected.keys()
    differences = [k for k in actual if not torch.equal(actual[k], expected[k])]
    assert not differences, differences
    del expected
    # Reconfiguration must clear stereo features and restore/reinstall overrides.
    model.configure_tracking_acceleration(options)
    restored = dict(tensors(model.infer(batch)))
    assert all(torch.equal(v, restored[k]) for k, v in actual.items())
    report = dict(complete=True, tensors=len(actual), differences=differences,
        configured_schedule=[8, 4], actual_dispatch=graph, reconfiguration_exact=True,
        startup_backend=model.startup_timings['backend'], gpu=torch.cuda.get_device_name())
    Path(a.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
