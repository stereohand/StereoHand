"""Isolated radius/dilation ablation on top of the e7a5f12 runtime.

Only redirect the feature-refinement kernel call. Geometric initialization,
the existing +/-12 projection prefilter, FP32 acceptance scoring, reverse
cycle gates, and all core source files remain unchanged.
"""
import argparse
from contextlib import contextmanager
from functools import lru_cache
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereohand.slam import factor_search

SCHEDULES = ((12, 1), (8, 1), (4, 1), (8, 2), (4, 2), (3, 1), (2, 1), (1, 1), (0, 1))


@lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load
    return load(name='stereohand_mast3r_schedule_ablation_v1',
                sources=[str(Path(__file__).with_name('matching_schedule.cu'))],
                extra_cuda_cflags=['-O3'], verbose=False)


def description(radius, dilation):
    return dict(radius=radius, dilation_max=dilation,
                stages=list(range(dilation, 0, -1)), precision='fp16', block=128,
                candidate_evaluations_upper_bound=dilation*(2*radius+1)**2,
                first_stage_radius_px=radius*dilation,
                cumulative_recenter_reach_px=radius*dilation*(dilation+1)//2,
                source_commit='e7a5f12bd46ffe2a506509493140d8e935335729',
                initialization='unchanged geometry, including +/-12 projection prefilter',
                score_acceptance='FP32 cosine >=0.65 both ways, cycle <=2 px',
                official_semantics='recenter at previous best; retain maximum across stages',
                zero_radius_note=('Rounded geometric projection only; cosine gates retained, reverse cycle no longer discriminates'
                                  if radius == 0 else None))


@contextmanager
def schedule(radius, dilation):
    if (radius, dilation) not in SCHEDULES:
        raise ValueError('Schedule not in the requested ablation cases')
    native = extension()
    previous = factor_search.extension

    class Proxy:
        calls = 0

        def refine_matches(self, target, queries, centers, original_radius, original_dilation, block):
            if (original_radius, original_dilation, block) != (12, 1, 128):
                raise ValueError('This ablation expects the unchanged FP16 radius-12 caller')
            self.calls += 1
            return native.refine_matches(target, queries, centers, radius, dilation, block)

    proxy = Proxy()
    factor_search.extension = lambda: proxy
    try:
        yield proxy
    finally:
        factor_search.extension = previous


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--radius', type=int, required=True)
    p.add_argument('--dilation', type=int, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    from stereohand.cli import load_config
    from benchmark_loop_acceleration import full
    config = load_config(a.config)
    options = config['model']['tracking_acceleration']
    assert config['matching_backend'] == 'mast3r_fp16'
    assert (options['stereo_forward_iters'], options['stereo_reverse_iters']) == (8, 4)
    assert options['loop_geometry_only'] and options['loop_gpu_conversion'] and options['pi3_encoder_cache_mib'] == 1024
    identity = description(a.radius, a.dilation)
    config['matching_schedule_ablation'] = identity
    config['matching_radius'] = a.radius
    config['matching_dilation'] = a.dilation
    config_path = a.output.with_name(a.output.name+'.config.json')
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2))
    full(argparse.Namespace(config=str(config_path), output=str(a.output), variant='all'))
    identity['kernel_calls'] = json.loads((a.output/'SUCCESS.json').read_text())['matching_search_calls']
    (a.output/'SEARCH_SCHEDULE.json').write_text(json.dumps(identity, indent=2))
    print('SCHEDULE_COMPLETE', json.dumps(identity), flush=True)


if __name__ == '__main__':
    main()
