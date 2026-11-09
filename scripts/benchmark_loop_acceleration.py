"""Read/write-excluded, warmed loop acceleration comparisons."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereohand.cli import load_config, make_sequence
from stereohand.slam.shared_heads import SharedHeads
from stereohand.slam.stereo_feature_cache import StereoFeatureCache
from stereohand.slam.image_encoder_cache import ImageEncoderCache
from profile_pipeline import Timings


def gpu(batch):
    return {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}


def ready(a):
    c = load_config(a.config)
    if getattr(a,'threshold',None) is not None:c['keyframe_threshold']=a.threshold
    if getattr(a,'denominator',None) is not None:c['keyframe_denominator']=a.denominator
    c.update(matching_build='lazy', keyframe_coverage_backend='torch',
             ba_backend='cuda', local_ba_backend='cuda', global_ba_policy=c.get('global_ba_policy','keyframe'),
             audit_factor_hashes=True, hand_refinement=True)
    c['model']['tracking_acceleration'].update(loop_geometry_only=a.variant in ('mask','all'),
        loop_gpu_conversion=a.variant in ('gpu','all'), pi3_encoder_cache_mib=1024 if a.variant in ('encoder','all') else 0)
    torch.set_num_threads(4); torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = SharedHeads(c['model'])
    seq = make_sequence(c['sequence'])
    seq.frames = seq.frames[:150]; seq.timestamps = seq.timestamps[:150]; seq.source_ids = seq.source_ids[:150]
    # Decode every input before measured reconstruction. GT is never loaded here.
    for first in range(0, len(seq), 16):
        seq.batch(list(range(first, min(first+16, len(seq)))))
    return c, model, seq


def full(a):
    from stereohand.slam.cuda_ba import extension
    import stereohand.reconstruction as reconstruction
    import stereohand.slam.loop as loop
    import stereohand.slam.history_graph as history_graph
    import stereohand.slam.factors as factors
    extension()
    c, model, seq = ready(a)
    f, r = 8, 4; runner = model.cuda_acceleration.graphs['ffs']
    c['model']['tracking_acceleration'] = dict(model.tracking_acceleration)
    # Standard tracking shapes; prewarm graph capture, RoPE kernels and heads.
    tracking_shapes=set()
    persistent=1
    for start in range(1,len(seq),c.get('n_new',13)):
        tracking_shapes.add(min(persistent,c.get('n_his',3))+min(c.get('n_new',13),len(seq)-start))
        persistent+=1
    # Also warm smaller history counts when a window promotes no keyframe.
    tracking_shapes.update(h+min(c.get('n_new',13),len(seq)-start) for start in range(1,len(seq),c.get('n_new',13)) for h in range(1,c.get('n_his',3)+1))
    for n in sorted(tracking_shapes):
        pred = model.infer(gpu(seq.batch(list(range(n))))); del pred
    # Core history uses n_his-1 candidates; the old loop policy has top-k=3.
    retrieval_shapes=(range(2,c.get('n_his',3)+1) if c.get('keyframe_topology')=='core_aux'
                      else range(2,5) if c.get('loop',True) else [])
    for n in retrieval_shapes:
        pred = model.infer(gpu(seq.batch(list(range(n)))), include_mano=False,
                           include_mask=not model.tracking_acceleration.get('loop_geometry_only', False))
        del pred
    model.stereo_feature_cache = StereoFeatureCache(512)
    model.pi3.image_encoder_cache = ImageEncoderCache(model.tracking_acceleration.get('pi3_encoder_cache_mib', 0))
    runner.calls.clear(); runner.graph.replays = 0; runner.graph.fallbacks = 0
    for rope in model.cuda_acceleration.ropes: rope.calls = 0
    torch.cuda.synchronize()
    capture = runner.graph.capture_seconds
    t = Timings(); t.model(model)
    original_infer = model.infer
    def infer(batch, *args, **kwargs):
        previous = t.phase; t.phase = 'tracking' if kwargs.get('include_mano', True) else 'loop'
        try:
            with t.section(t.phase+'/inference'):
                return original_infer(batch, *args, **kwargs)
        finally: t.phase = previous
    t.replace(model, 'infer', infer)
    original_propose = loop.LoopClosure.propose
    def propose(self, *args, **kwargs):
        previous = t.phase; t.phase = 'loop'
        try:
            with t.section('loop/proposal'):
                return original_propose(self, *args, **kwargs)
        finally: t.phase = previous
    t.replace(loop.LoopClosure, 'propose', propose)
    t.wrap(reconstruction, 'solve', 'local_BA')
    t.wrap(history_graph.KeyframeGraph, 'optimize', 'global_BA_with_graph_assembly')
    t.wrap(reconstruction, 'build_tracking_factors', 'matching_and_selection')
    t.wrap(factors, 'build_factors', 'factor_build')
    t.wrap(loop, 'verify_pair', 'PnP_verification')
    t.wrap(loop.LoopClosure, 'register', 'retrieval')
    t.phase = 'tracking'
    try:
        result = reconstruction.reconstruct(seq, c, a.output, model=model)
        profile = t.report()
        wall = profile['wall_inclusive']
        execution = dict(tracking_network=result['inference_seconds'],
            tracking_matching=result['build_seconds'], loop_proposal=result.get('loop_proposal_seconds',0.),
            local_BA=wall.get('tracking/local_BA', {}).get('seconds', 0.),
            global_BA_with_graph_assembly=wall.get('tracking/global_BA_with_graph_assembly', {}).get('seconds', 0.))
        profile.update(reconstruction=result, gpu=torch.cuda.get_device_name(),
            iterations=[f, r], variant=a.variant, execution_seconds=execution, measured_compute_seconds=sum(execution.values()),
            excluded_graph_capture_seconds=capture,
            timing_scope='Sum of disjoint measured compute stages; inputs resident, model loaded, graphs prewarmed. '
                'Includes runtime CPU/GPU transfers. Excludes file reads/writes, model loading, capture, '
                'final hand refinement/export, and uninstrumented graph bookkeeping. Not end-to-end wall time.')
        (Path(a.output)/'EXECUTION.json').write_text(json.dumps(profile, indent=2))
        print('FULL_COMPLETE', f, r, json.dumps(execution), flush=True)
    finally:
        t.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True); p.add_argument('--output', required=True)
    p.add_argument('--variant', choices=['baseline','mask','gpu','encoder','all'], required=True)
    p.add_argument('--threshold',type=float)
    p.add_argument('--denominator',choices=['full_image','valid_static'])
    full(p.parse_args())
