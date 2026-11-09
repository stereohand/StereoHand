import argparse
import json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('reference', type=Path)
p.add_argument('candidate', type=Path)
p.add_argument('--refinement-atol',type=float,default=0.,help='Tolerance for refined floating-point hand arrays only')
a = p.parse_args()
report = {'npz': {}, 'json': {}, 'complete': True}
for name in ('trajectory.npz', 'hands_camera_raw.npz', 'hands_world_raw.npz',
             'hands_camera.npz', 'hands_world.npz'):
    with np.load(a.reference/name) as old, np.load(a.candidate/name) as new:
        differences = []
        largest = 0.0
        for key in sorted(set(old.files)|set(new.files)):
            if key not in old or key not in new:
                differences.append(key)
                continue
            x, y = old[key], new[key]
            floats = x.dtype.kind in 'fc' and y.dtype.kind in 'fc'
            tolerance = a.refinement_atol if name in ('hands_camera.npz','hands_world.npz') else 0.
            equal = x.dtype == y.dtype and x.shape == y.shape and (
                np.allclose(x,y,atol=tolerance,rtol=0,equal_nan=True) if floats and tolerance else np.array_equal(x,y,equal_nan=floats))
            if not equal:
                differences.append(key)
            if floats and x.shape == y.shape:
                valid = np.isfinite(x) & np.isfinite(y)
                if valid.any():
                    largest = max(largest, float(np.max(np.abs(x[valid]-y[valid]))))
        report['npz'][name] = {'arrays': len(new.files), 'mismatches': differences,
                               'max_abs_error': largest, 'nan_policy': 'equal','atol':tolerance}
        report['complete'] &= not differences
for name in ('poses.json', 'keyframes.json', 'eye_log_scales.json'):
    equal = json.loads((a.reference/name).read_text()) == json.loads((a.candidate/name).read_text())
    report['json'][name] = {'exact': equal}
    report['complete'] &= equal
old = json.loads((a.reference/'SUCCESS.json').read_text())
new = json.loads((a.candidate/'SUCCESS.json').read_text())
fields = ('frames', 'keyframes', 'N_his', 'N_new', 'loop', 'ba_backend',
          'local_ba_backend', 'global_ba_policy', 'global_calls', 'global_applied',
          'graph_edges', 'accepted_windows', 'tracking_decode_calls', 'valid_hands',
          'mask_step', 'mano_step', 'loop_queries', 'loop_pi3_calls',
          'loop_edges_applied', 'loop_verified_pairs')
report['protocol_and_graph_mismatches'] = [k for k in fields if old.get(k) != new.get(k)]
report['complete'] &= not report['protocol_and_graph_mismatches']
report['seconds'] = {'reference': old['seconds'], 'candidate': new['seconds']}
report['startup'] = new.get('model_startup')
def loop_rows(root):
    config = json.loads((root/'SUCCESS.json').read_text())
    filename = 'core_retrieval.jsonl' if config.get('core_retrieval') else 'loops.jsonl'
    return [{k: v for k, v in json.loads(line).items() if k != 'seconds'}
            for line in (root/filename).read_text().splitlines()]
old_loops, new_loops = loop_rows(a.reference), loop_rows(a.candidate)
report['loops'] = {'receipts_exact_excluding_seconds': old_loops == new_loops,
                  'queries': len(new_loops),
                  'candidate_checks': sum(len(r['checks']) for r in new_loops),
                  'accepted_pairs': sum(c['accepted'] for r in new_loops for c in r['checks']),
                  'applied_edges': sum(r['edges_applied'] for r in new_loops)}
report['complete'] &= old_loops == new_loops
def windows(root):
    return [json.loads(line) for line in (root/'windows.jsonl').read_text().splitlines()]
wa, wb = windows(a.reference), windows(a.candidate)
keys = ('keyframe_decisions', 'inference_frame_indices', 'factor_pairs', 'used_pred_pose')
report['matching'] = {key: [r[key] for r in wa] == [r[key] for r in wb] for key in keys}
report['matching']['local_factor_hashes_exact'] = (
    all(r['factors_sha256'] for r in wa+wb) and
    [r['factors_sha256'] for r in wa] == [r['factors_sha256'] for r in wb])
report['complete'] &= all(report['matching'].values())
print(json.dumps(report, indent=2))
if not report['complete']:
    raise SystemExit(1)
