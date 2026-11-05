"""Same-input GPU factor/selection comparison and full-scene A/B runs."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def write(path, data):
    path.write_text(json.dumps(data, indent=2))


def reference_module(name, file):
    spec = importlib.util.spec_from_file_location('stereohand.slam.'+name, ROOT/'tests/reference_matching'/file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare_tensors(a, b, path='batch'):
    import torch
    if torch.is_tensor(a):
        if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a, b):
            delta = float((a.float()-b.float()).abs().max()) if a.numel() and a.shape == b.shape else None
            raise AssertionError((path, a.shape, b.shape, delta))
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), (path, a.keys(), b.keys())
        for k in a:compare_tensors(a[k], b[k], path+'/'+str(k))
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):compare_tensors(x, y, path+'/'+str(i))
    else:
        assert a == b, (path, a, b)


def micro(a):
    import torch
    import numpy as np
    sys.path.insert(0, str(ROOT))
    from stereohand.cli import load_config, make_sequence
    from stereohand.slam.shared_heads import SharedHeads
    from stereohand.slam.factor_cache import build_tracking_factors, FactorCache, temporal_edges
    from stereohand.slam.history_keyframes import OnlineKeyframes
    from stereohand.slam.settings import BASE
    original = reference_module('_original_factors', 'factors.py')
    OriginalSelector = reference_module('_original_selector', 'history_keyframes.py').OnlineKeyframes
    torch.set_num_threads(4);torch.manual_seed(123);np.random.seed(123)
    torch.backends.cuda.matmul.allow_tf32=False
    config = load_config(a.config)
    sequence = make_sequence(config['sequence'])
    out = Path(a.output);out.mkdir(parents=True, exist_ok=False)
    model = SharedHeads(config['model']);model.pi3.model.conf_head.float()
    ids = list(range(16));nh=3
    data = sequence.batch(ids)
    def move(x):
        if torch.is_tensor(x):return x.cuda()
        if isinstance(x, dict):return {k:move(v) for k, v in x.items()}
        return x
    with torch.no_grad():pred = model.infer(move(data))
    pairs = {}
    for i in range(len(ids)):
        for st in ((2*i, 2*i+1), (2*i+1, 2*i)):pairs[st] = None
    for i in range(len(ids)-1):pairs.update(dict.fromkeys(temporal_edges(i, i+1)))
    for i in range(len(ids)):
        for j in range(i+1, len(ids)):pairs.update(dict.fromkeys(temporal_edges(i, j)))
    stub = dict(frame_indices=ids, source_frame_ids=data['source_frame_ids'][0].tolist(),
                new_keyframes=[], decisions=[], factors=[dict(source=s, target=t) for s, t in pairs])
    h, w = pred['image_hw'];C=torch.ones((len(ids),2,h,w),device='cuda');spec=dict(BASE,hand=False)
    def timed(fn):
        torch.cuda.synchronize();start=time.perf_counter()
        result=fn();torch.cuda.synchronize()
        return result, time.perf_counter()-start
    with torch.no_grad():
        reference, first = timed(lambda: original.build_factors(stub,pred,C,data['right_support'][0,:,0],{}))
        oldsel=OriginalSelector(config['model'],.333)
        olddec=oldsel.decide(ids,pred,data,reference,spec,nh=nh)
        selector=OnlineKeyframes(config['model'],.333)
        (candidate, decisions, stats), first_lazy=timed(lambda: build_tracking_factors(
            stub,pred,C,data['right_support'][0,:,0],{},selector,data,spec,nh,True))
        assert olddec==decisions, (olddec,decisions)
        compare_tensors(oldsel.masks,selector.masks,'motion_masks')
        ref_by={(x['source'],x['target']):x for x in reference['factors']}
        for item in candidate['factors']:
            compare_tensors(ref_by[item['source'],item['target']],item,'factor')
        for key in ('K','E','pred_poses'):compare_tensors(reference[key],candidate[key],key)
        del candidate
        # Independently exercise get() in scrambled order; exhaustively compare
        # both temporal directions, stereo factors and every diagnostic field.
        cache=FactorCache(stub,pred,C,data['right_support'][0,:,0],{})
        for st in reversed(list(pairs)):compare_tensors(ref_by[st],cache.get(*st),str(st))
        assert len(cache.items)==len(pairs)
        del cache
        write(out/'EQUIVALENCE.json',dict(passed=True,all_factors_compared=len(pairs),
              decisions_equal=True,masks_equal=True,all_factor_fields_bitwise_equal=True,statistics=stats))
        print('EQUIVALENCE_PASS',stats,flush=True)
        # Warm both selection implementations. Report selection independently
        # on materialized factors so lazy search is not mislabeled selection.
        samples={'eager_build_and_selection':[],'lazy_build_and_selection':[],
                 'selection_original':[],'selection_counts':[]}
        for r in range(a.repeats):
            for name in (['eager','lazy'] if r%2==0 else ['lazy','eager']):
                def run():
                    if name=='eager':
                        batch=original.build_factors(stub,pred,C,data['right_support'][0,:,0],{})
                        return OriginalSelector(config['model'],.333).decide(ids,pred,data,batch,spec,nh=nh)
                    return build_tracking_factors(stub,pred,C,data['right_support'][0,:,0],{},
                          OnlineKeyframes(config['model'],.333),data,spec,nh,True)
                result,dt=timed(run);del result
                samples[name+'_build_and_selection'].append(dt)
            for name,cls in [('selection_original',OriginalSelector),('selection_counts',OnlineKeyframes)]:
                _,dt=timed(lambda:cls(config['model'],.333).decide(ids,pred,data,reference,spec,nh=nh))
                samples[name].append(dt)
            print('BENCHMARK',r,{k:round(v[-1],4) for k,v in samples.items()},flush=True)
        medians={k:statistics.median(v) for k,v in samples.items()}
        result=dict(gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,
                    frames=16,image_hw=[h,w],repeats=a.repeats,
                    samples_seconds=samples,median_seconds=medians,statistics=stats,
                    build_speedup=medians['eager_build_and_selection']/medians['lazy_build_and_selection'],
                    selection_speedup=medians['selection_original']/medians['selection_counts'],
                    exact_factor_equivalence=True)
        write(out/'BENCHMARK.json',result)
        print('MICRO_COMPLETE',result['build_speedup'],flush=True)


def full(a):
    if a.variant=='reference' and not a.reference_code:
        raise ValueError('--reference-code is required for a reference full run')
    sys.path.insert(0,str(Path(a.reference_code).resolve() if a.variant=='reference' else ROOT))
    import torch
    from stereohand.cli import load_config,make_sequence
    from stereohand.reconstruction import reconstruct
    from stereohand.slam.cuda_ba import extension
    c=load_config(a.config)
    c.update(ba_backend='cuda',local_ba_backend='cuda',global_ba_policy='keyframe',
             audit_factor_hashes=True,hand_refinement=True,matching_build='lazy')
    c['keyframe_coverage_backend']=a.coverage_backend
    extension()
    seq=make_sequence(c['sequence'])
    seq.frames=seq.frames[:150];seq.timestamps=seq.timestamps[:150];seq.source_ids=seq.source_ids[:150]
    result=reconstruct(seq,c,a.output)
    write(Path(a.output)/'RUN_IDENTITY.json',dict(variant=a.variant,
          gpu=torch.cuda.get_device_name(),frames=len(seq),source=str(ROOT),results=result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    p.add_argument('--mode',choices=['micro','full'],required=True)
    p.add_argument('--variant',choices=['reference','lazy'],default='lazy');p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--reference-code',help='Checkout containing the pre-change reconstruction implementation')
    p.add_argument('--coverage-backend',choices=['torch','cuda'],default='torch')
    a=p.parse_args()
    (micro if a.mode=='micro' else full)(a)
