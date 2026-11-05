"""Opt-in stage timing; wraps the production pipeline without changing its math.

Wall stages synchronize CUDA at their boundaries. CUDA event children are
inclusive and must not be added to their parents. Profiling adds overhead.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from functools import wraps
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class Timings:
    def __init__(self):
        self.phase = 'setup'
        self.wall = defaultdict(list)
        self.events = defaultdict(list)
        self.restores = []
        self.inputs = []

    @contextmanager
    def section(self, name):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        try:
            yield
        finally:
            torch.cuda.synchronize()
            self.wall[name].append(time.perf_counter()-begin)

    def replace(self, obj, name, value):
        old = getattr(obj, name)
        setattr(obj, name, value)
        self.restores.append((obj, name, old))

    def wrap(self, obj, name, label, gpu=False):
        original = getattr(obj, name)
        @wraps(original)
        def timed(*args, **kwargs):
            key = self.phase + '/' + label
            if not gpu:
                with self.section(key):
                    return original(*args, **kwargs)
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            try:
                return original(*args, **kwargs)
            finally:
                stop.record()
                self.events[key].append((start, stop))
        self.replace(obj, name, timed)

    def model(self, model):
        modules = [('FFS', model.stereo), ('Pi3', model.pi3),
                   ('Pi3_encoder', model.pi3.model.encoder),
                   ('matching_decoder', model.correspond_decoder),
                   ('matching_head', model.correspond_head)]
        modules += [(name, getattr(model.pi3.model, name)) for name in
                    ('camera_decoder', 'camera_head', 'point_decoder', 'point_head')]
        for label, module in modules:
            self.wrap(module, 'forward', label, gpu=True)
        self.wrap(model.pi3.model, 'decode', 'Pi3_joint_decoder', gpu=True)
        self.wrap(model.stereo, '_run', 'FFS_single_direction', gpu=True)
        for name in ('mask', 'mano'):
            for fusion in getattr(model, name).stereo_fusion:
                self.wrap(fusion, 'forward', name + '_stereo_fusion', gpu=True)

    def report(self):
        torch.cuda.synchronize()
        def summary(rows):
            return {k: {'calls': len(v), 'seconds': sum(v),
                        'mean_ms': 1000*sum(v)/len(v), 'max_ms': 1000*max(v)}
                    for k, v in sorted(rows.items()) if v}
        gpu = {k: [a.elapsed_time(b)/1000 for a, b in values]
               for k, values in self.events.items()}
        return {'wall_inclusive': summary(self.wall), 'cuda_event_inclusive': summary(gpu),
                'inference_inputs': self.inputs,
                'timing_note': 'Nested timings are inclusive. CUDA events include stream idle gaps; '
                               'wall boundaries synchronize. Profiling adds overhead. Custom BA extension '
                               'compilation is excluded; first-use model/kernel overhead is included.'}

    def close(self):
        for obj, name, old in reversed(self.restores):
            setattr(obj, name, old)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--frames', type=int)
    p.add_argument('--no-refinement', action='store_true')
    p.add_argument('--audit-factor-hashes', action='store_true')
    p.add_argument('--matching-build', choices=['eager', 'lazy'])
    p.add_argument('--coverage-backend', choices=['torch', 'cuda'])
    a = p.parse_args()
    from stereohand.cli import load_config, make_sequence
    from stereohand.slam.cuda_ba import extension
    from stereohand.slam.shared_heads import SharedHeads
    from stereohand.slam.history_keyframes import OnlineKeyframes
    from stereohand.hand_results import HandResults
    import stereohand.reconstruction as reconstruction
    import stereohand.slam.factors as factors
    import stereohand.slam.loop as loop
    import stereohand.geometry as geometry
    import stereohand.refinement.cli as refinement

    c = load_config(a.config)
    c.update(ba_backend='cuda', local_ba_backend='cuda', global_ba_policy='keyframe',
             audit_factor_hashes=a.audit_factor_hashes)
    if a.matching_build:
        c['matching_build'] = a.matching_build
    if a.coverage_backend:
        c['keyframe_coverage_backend'] = a.coverage_backend
    c['hand_refinement'] = not a.no_refinement
    out = Path(a.output)
    if out.exists():
        raise FileExistsError(out)
    extension()
    t = Timings()
    with t.section('setup/sequence'):
        sequence = make_sequence(c['sequence'])
        if a.frames:
            sequence.frames = sequence.frames[:a.frames]
            sequence.timestamps = sequence.timestamps[:a.frames]
            sequence.source_ids = sequence.source_ids[:a.frames]
    t.wrap(sequence, 'batch', 'input_batch')
    init = SharedHeads.__init__
    def model_init(self, *args, **kwargs):
        with t.section('setup/model_load_and_audit'):
            init(self, *args, **kwargs)
        t.model(self)
        from infinihand.models.lingbotmap_hand_v6 import LingBotMapHand
        forward = LingBotMapHand.forward
        @wraps(forward)
        def hand_forward(module, *args, **kwargs):
            name = kwargs.get('heads', 'all')
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            try:
                return forward(module, *args, **kwargs)
            finally:
                stop.record()
                t.events[t.phase + '/' + name + '_head_branch'].append((start, stop))
        t.replace(LingBotMapHand, 'forward', hand_forward)
    t.replace(SharedHeads, '__init__', model_init)
    infer = SharedHeads.infer
    def timed_infer(self, batch, *args, **kwargs):
        previous = t.phase
        t.phase = 'tracking' if kwargs.get('include_mano', True) else 'loop'
        ids = batch['source_frame_ids'].detach().cpu().reshape(-1).tolist()
        t.inputs.append({'phase': t.phase, 'frame_ids': ids})
        try:
            with t.section(t.phase + '/inference'):
                return infer(self, batch, *args, **kwargs)
        finally:
            t.phase = previous
    t.replace(SharedHeads, 'infer', timed_infer)
    propose = loop.LoopClosure.propose
    def timed_propose(self, *args, **kwargs):
        previous = t.phase
        t.phase = 'loop'
        try:
            with t.section('loop/proposal'):
                return propose(self, *args, **kwargs)
        finally:
            t.phase = previous
    t.replace(loop.LoopClosure, 'propose', timed_propose)
    t.wrap(loop.LoopClosure, '__init__', 'SALAD_load')
    t.wrap(loop.LoopClosure, 'register', 'SALAD_retrieval')
    t.wrap(loop.LeftDatabase, 'update', 'descriptor_retrieval')
    t.wrap(loop, 'verify_pair', 'PnP_verification')
    t.wrap(factors, 'build_factors', 'factor_build')
    t.replace(reconstruction, 'build_factors', factors.build_factors)
    for name in ('search', 'prepare', 'stereo_gate', 'background_masks'):
        t.wrap(factors, name, name, gpu=True)
    if hasattr(reconstruction, 'build_tracking_factors'):
        from stereohand.slam import factor_cache
        t.wrap(reconstruction, 'build_tracking_factors', 'tracking_build_and_selection')
        for name in ('search', 'prepare', 'stereo_gate', 'background_masks'):
            t.wrap(factor_cache, name, name, gpu=True)
    t.wrap(OnlineKeyframes, 'decide', 'keyframe_selection')
    t.wrap(HandResults, 'add', 'hand_export_to_cpu')
    t.wrap(HandResults, 'export', 'hand_write_npz')
    t.wrap(refinement, 'refine_in_place', 'beta_sg5_and_export')
    for name in ('rectify', 'correspondence'):
        t.wrap(geometry, name, name, gpu=True)
    t.phase = 'tracking'
    try:
        with t.section('total/reconstruction'):
            result = reconstruction.reconstruct(sequence, c, out)
        report = dict(t.report(), reconstruction=result, gpu=torch.cuda.get_device_name(),
                      torch_version=torch.__version__, frames=len(sequence))
        report['timing_note'] += (' In lazy matching mode, keyframe_selection includes '
            'on-demand factor builds; tracking_build_and_selection covers the full '
            'tracking matching stage. factor_build remains the eager/loop builder.')
        (out/'PROFILE.json').write_text(json.dumps(report, indent=2))
        print('PROFILE_COMPLETE', out/'PROFILE.json', flush=True)
    finally:
        t.close()


if __name__ == '__main__':
    main()
