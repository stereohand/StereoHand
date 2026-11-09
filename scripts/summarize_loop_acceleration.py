"""Summarize completed single-change and combined loop experiments."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    root = p.parse_args().root
    pairs = [('a', 'baseline'), ('a', 'mask'), ('b', 'gpu'), ('c', 'encoder'), ('a', 'all')]
    rows = []; receipts = {}
    for group, mode in pairs:
        d = root/f'group_{group}'
        comparison = json.loads((d/f'{mode}_COMPARISON.json').read_text())
        assert comparison['complete'], (group, mode, comparison)
        baseline = json.loads((d/'baseline/EXECUTION.json').read_text())
        value = json.loads((d/mode/'EXECUTION.json').read_text())
        wall = value['wall_inclusive']; events = value['cuda_event_inclusive']
        execution = value['execution_seconds']; stats = value['reconstruction']['tracking_acceleration']
        row = dict(mode=mode, group=group, downstream_exact=True,
            core_seconds=value['measured_compute_seconds'],
            core_reduction_pct=100*(1-value['measured_compute_seconds']/baseline['measured_compute_seconds']),
            tracking_network_seconds=execution['tracking_network'],
            tracking_matching_seconds=execution['tracking_matching'],
            loop_total_seconds=execution['loop_proposal'],
            loop_reduction_pct=100*(1-execution['loop_proposal']/baseline['execution_seconds']['loop_proposal']),
            loop_network_seconds=wall['loop/inference']['seconds'],
            loop_matching_seconds=wall['loop/factor_build']['seconds'],
            loop_pnp_seconds=wall['loop/PnP_verification']['seconds'],
            loop_retrieval_seconds=wall['loop/retrieval']['seconds'],
            loop_encoder_seconds=events.get('loop/Pi3_encoder', {}).get('seconds', 0.),
            global_ba_seconds=execution['global_BA_with_graph_assembly'],
            local_ba_seconds=execution['local_BA'],
            encoder_batches_skipped=stats['encoder']['skipped_batches'],
            encoder_cache_bytes=stats['encoder']['bytes'],
            peak_gpu_bytes=value['reconstruction']['peak_gpu_bytes'])
        rows.append(row); receipts[f'{group}/{mode}'] = comparison
    out = root/'evaluation'; out.mkdir(exist_ok=True)
    report = dict(complete=True, frames=150, ffs_schedule=[8, 4], rows=rows,
        initial_ablation_includes_first_use_loop_kernel_overhead=True,
        timing_scope='Disjoint network, matching/selection, loop proposal, local BA and global BA/graph assembly. '
            'Excludes input reads, output writes, loading, capture, final MANO refinement/export and unmeasured bookkeeping. '
            'Each full variant is measured once; reductions use its same-card 8/4 control.',
        comparisons=receipts)
    warm = root/'group_warm'
    if (warm/'all_COMPARISON.json').exists() and (warm/'all_COMPARISON.json').stat().st_size:
        data = {}
        for mode in ('baseline', 'all'):
            check = json.loads((warm/f'{mode}_COMPARISON.json').read_text())
            assert check['complete'], check
            value = json.loads((warm/mode/'EXECUTION.json').read_text())
            data[mode] = dict(core_seconds=value['measured_compute_seconds'],
                execution_seconds=value['execution_seconds'],
                wall_inclusive=value['wall_inclusive'],
                cuda_event_inclusive=value['cuda_event_inclusive'],
                acceleration=value['reconstruction']['tracking_acceleration'],
                peak_gpu_bytes=value['reconstruction']['peak_gpu_bytes'],
                comparison=check)
        data['core_reduction_pct'] = 100*(1-data['all']['core_seconds']/data['baseline']['core_seconds'])
        data['loop_reduction_pct'] = 100*(1-data['all']['execution_seconds']['loop_proposal']/data['baseline']['execution_seconds']['loop_proposal'])
        data['network_reduction_pct'] = 100*(1-data['all']['wall_inclusive']['loop/inference']['seconds']/data['baseline']['wall_inclusive']['loop/inference']['seconds'])
        report['warmed_pair'] = data
    (out/'SUMMARY.json').write_text(json.dumps(report, indent=2))
    with (out/'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == '__main__': main()
