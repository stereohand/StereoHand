"""Collect the paired 6c84bcb / CUDA FP16 integration receipts."""
import argparse
import html
import json
from pathlib import Path

import numpy as np


def read(root, name):
    return json.loads((root/name).read_text())


def rows(root, name):
    return [json.loads(line) for line in (root/name).read_text().splitlines()]


def loop_pairs(records):
    return [(r['query'], check['candidate']) for r in records if not r.get('rollback')
            for check in r['checks'] if check['accepted']]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--gt', type=Path, required=True)
    a = p.parse_args()
    with np.load(a.gt) as gt:
        ids, stamps = gt['source_frame_ids'], gt['timestamps']
    report = dict(base_commit='6c84bcbc76b2955f1972b422123f14d8dbfd63f4',
                  official_commit='e6f4e3d474fad0e11f561482012be864ba8c3f17',
                  scene='EgoPro 01d27f3f-756a-4751-a52c-15904aa129c1',
                  scope='Single A800, serial, 150 timestamps, fixed weights and 8/4 FFS; three accelerations on',
                  tests=read(a.root, 'TESTS.json'),
                  adapter_equivalence=read(a.root, 'ADAPTER_EQUIVALENCE.json'),
                  baseline_equivalence=read(a.root, 'BASELINE_EQUIVALENCE.json')['complete'],
                  cache_sources=read(a.root, 'CACHE_SOURCES.json'), runs=[])
    for name in ('reference', 'candidate'):
        root = a.root/name
        execution = read(root, 'EXECUTION.json')
        result = read(root, 'SUCCESS.json')
        validation = read(root, 'VALIDATION.json')
        options = result['tracking_acceleration']['options']
        with np.load(root/'trajectory.npz') as trajectory:
            aligned = (np.array_equal(trajectory['source_frame_ids'], ids) and
                       np.allclose(trajectory['timestamps']-trajectory['timestamps'][0],
                                   stamps-stamps[0], rtol=0, atol=1e-6))
        report['runs'].append(dict(
            name=name, backend=read(root, 'protocol.json')['config']['matching_backend'],
            frames=result['frames'], keyframes=result['keyframes'],
            tracking_matching_seconds=result['build_seconds'],
            loop_matching_seconds=execution['wall_inclusive']['loop/factor_build']['seconds'],
            matching_seconds=result['build_seconds']+execution['wall_inclusive']['loop/factor_build']['seconds'],
            compute_seconds=execution['measured_compute_seconds'],
            timing_scope=execution['timing_scope'],
            reconstruction_wall_seconds=result['seconds'],
            se3_ate_cm=validation['candidate']['rmse_cm'],
            sim3_ate_cm=validation['sim3_candidate']['rmse_cm'],
            p95_cm=validation['candidate']['p95_cm'], rpe=validation['rpe_candidate'],
            quality_gate=validation['quality_gate'], gt_frame_alignment=bool(aligned),
            same_keyframes=validation['same_keyframes'], same_windows=validation['same_windows'],
            factor_hashes_match=validation['factor_hashes_match'],
            graph_edges=result['graph_edges'], loop_edges=result['loop_edges_applied'],
            camera_hand_max_delta=validation['camera_hand_max_delta'],
            world_hand_export_consistent=validation['world_hand_export_consistent'],
            hand_validity_equal=validation['hand_validity_equal'],
            tracking_acceleration=options))
    base, candidate = report['runs']
    wa, wb = [rows(a.root/name, 'windows.jsonl') for name in ('reference', 'candidate')]
    la, lb = [rows(a.root/name, 'loops.jsonl') for name in ('reference', 'candidate')]
    report['same_local_pair_topology'] = ([[x[:2] for x in r['factor_pairs']] for r in wa] ==
                                          [[x[:2] for x in r['factor_pairs']] for r in wb])
    report['same_accepted_loop_pairs'] = loop_pairs(la) == loop_pairs(lb)
    report['matching_speedup'] = base['matching_seconds']/candidate['matching_seconds']
    report['matching_time_reduction_pct'] = 100*(1-candidate['matching_seconds']/base['matching_seconds'])
    report['compute_time_reduction_pct'] = 100*(1-candidate['compute_seconds']/base['compute_seconds'])
    report['se3_ate_change_pct'] = 100*(candidate['se3_ate_cm']/base['se3_ate_cm']-1)
    options_ok = all(r['tracking_acceleration']['stereo_forward_iters'] == 8 and
                     r['tracking_acceleration']['stereo_reverse_iters'] == 4 and
                     r['tracking_acceleration']['loop_geometry_only'] and
                     r['tracking_acceleration']['loop_gpu_conversion'] and
                     r['tracking_acceleration']['pi3_encoder_cache_mib'] == 1024 for r in report['runs'])
    report['integration_gate'] = bool(
        report['tests']['complete'] and not report['tests']['skipped'] and
        report['adapter_equivalence']['complete'] and report['baseline_equivalence'] and
        report['cache_sources']['complete'] and options_ok and
        all(r['gt_frame_alignment'] and r['frames'] == 150 for r in report['runs']) and
        candidate['quality_gate'] and candidate['matching_seconds'] < base['matching_seconds'] and
        candidate['compute_seconds'] < base['compute_seconds'])
    (a.root/'INTEGRATION.json').write_text(json.dumps(report, indent=2))
    cells = []
    for r in report['runs']:
        values = (r['name'], f"{r['tracking_matching_seconds']:.2f}", f"{r['loop_matching_seconds']:.2f}",
                  f"{r['matching_seconds']:.2f}", f"{r['compute_seconds']:.2f}",
                  f"{r['se3_ate_cm']:.4f}", f"{r['sim3_ate_cm']:.4f}", r['keyframes'])
        cells.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in values)+'</tr>')
    page = '''<!doctype html><meta charset="utf-8"><title>StereoHand CUDA matching integration</title>
<style>body{font:16px system-ui;max-width:1100px;margin:40px auto;color:#172333}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd5df;padding:12px;text-align:right}th{background:#eef3f8}p{line-height:1.6}</style>
<h1>6c84bcb + official CUDA FP16 / radius 12</h1>
<p>Same 150-frame EgoPro scene; A800 single GPU, serial runs; FFS 8/4 and all three prior accelerations enabled.</p>
<table><tr><th>Variant</th><th>Tracking match s</th><th>Loop match s</th><th>Matching total s</th><th>Core compute s</th><th>SE3 ATE cm</th><th>Sim3 ATE cm</th><th>Keyframes</th></tr>'''+''.join(cells)+'''</table>
<p>Core compute is the sum of warmed, disjoint compute stages. It excludes input reads, output writes, initialization and final MANO refinement/export. This is one paired scene run; FP16 matches are not bitwise identical to Triton.</p>
<p><a href="INTEGRATION.json">Detailed validation receipts</a></p>'''
    (a.root/'index.html').write_text(page)
    print(json.dumps({k: report[k] for k in ('integration_gate', 'matching_speedup', 'matching_time_reduction_pct',
                                           'compute_time_reduction_pct', 'se3_ate_change_pct')}, indent=2))
    if not report['integration_gate']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
