"""Ordered single-change tests against the previously validated eager output."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time
import traceback
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereohand.cli import load_config, make_sequence
from stereohand.slam.shared_heads import SharedHeads
from stereohand.slam.stereo_feature_cache import StereoFeatureCache
from benchmark_tracking import tensors

BASE = dict(stereo_cache_mib=512, skip_reverse_geometry=True, reuse_tap_alignment=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--reference', required=True)
    p.add_argument('--modes', default='baseline,rope,ffs,rope_ffs')
    p.add_argument('--paired', action='store_true', help='Alternate warmed modes in each timing round')
    a = p.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=False)
    c = load_config(a.config)
    c['model']['tracking_acceleration'] = BASE
    torch.set_num_threads(4); torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = SharedHeads(c['model'])
    sequence = make_sequence(c['sequence'])
    cases = [([*range(16)], True), ([0,4,8,*range(16,29)], True),
             ([0,8,16,20], False), ([8,20,28,*range(29,42)], True),
             ([1,3,5,7,9,11,13,15], True)]
    batches = [{k:v.cuda() if torch.is_tensor(v) else v for k,v in sequence.batch(ids).items()}
               for ids, _ in cases]
    modes = dict(baseline=BASE, rope=dict(BASE,cuda_rope=True),
                 ffs=dict(BASE,ffs_cuda_graph=True),
                 rope_ffs=dict(BASE,cuda_rope=True,ffs_cuda_graph=True))
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cases=cases, modes={})
    for name in a.modes.split(','):
        row = dict(options=modes[name], comparisons=[], trials=[])
        report['modes'][name] = row
        try:
            model.configure_tracking_acceleration(modes[name])
            begin = time.perf_counter()
            for i, (batch, (_, mano)) in enumerate(zip(batches,cases)):
                prediction = model.infer(batch,include_mano=mano)
                values = {k:v.detach().cpu() for k,v in tensors(prediction)}
                del prediction
                ref = torch.load(Path(a.reference)/f'reference_{i}.pt',map_location='cpu',weights_only=True)
                diffs = {}
                for key in set(ref)|set(values):
                    if key not in ref or key not in values or ref[key].shape != values[key].shape:
                        diffs[key] = 'missing/shape'; continue
                    if ref[key].dtype != values[key].dtype or not torch.equal(ref[key],values[key]):
                        diff=(ref[key].float()-values[key].float()).abs()
                        diffs[key] = dict(max_abs=float(diff.max()) if diff.numel() else 0.,
                                          changed=int((ref[key]!=values[key]).sum()))
                row['comparisons'].append(dict(case=i,tensors=len(values),differences=diffs))
                del ref,values
                print('COMPARE',name,i,len(diffs),flush=True)
            torch.cuda.synchronize()
            row['warmup_and_comparison_seconds'] = time.perf_counter()-begin
            row['exact'] = all(not r['differences'] for r in row['comparisons'])
            row['warmup_stats'] = model.tracking_acceleration_stats()
            if a.paired:
                (out/'RESULT.json').write_text(json.dumps(report,indent=2))
                continue
            for trial in range(3):
                model.stereo_feature_cache = StereoFeatureCache(512)
                torch.cuda.reset_peak_memory_stats()
                times=[]
                for batch, (_, mano) in zip(batches,cases):
                    torch.cuda.synchronize(); start=time.perf_counter()
                    prediction=model.infer(batch,include_mano=mano)
                    torch.cuda.synchronize();times.append(time.perf_counter()-start)
                    del prediction
                data=dict(seconds=times,total_seconds=sum(times),
                          tracking_seconds=sum(t for t,(_,m) in zip(times,cases) if m),
                          loop_seconds=sum(t for t,(_,m) in zip(times,cases) if not m),
                          peak_gpu_bytes=torch.cuda.max_memory_allocated())
                data['reserved_gpu_bytes']=torch.cuda.max_memory_reserved()
                row['trials'].append(data)
                print('TRIAL',name,trial,json.dumps(data),flush=True)
            row['median']={k:statistics.median(t[k] for t in row['trials']) for k in
                           ('total_seconds','tracking_seconds','loop_seconds','peak_gpu_bytes','reserved_gpu_bytes')}
            row['stats']=model.tracking_acceleration_stats()
        except Exception:
            row['error']=traceback.format_exc();row['exact']=False
            print(row['error'],flush=True)
        (out/'RESULT.json').write_text(json.dumps(report,indent=2))
    if a.paired:
        names=a.modes.split(',')
        if not all(report['modes'][name].get('exact') for name in names):
            raise AssertionError('Cannot time a candidate that failed equivalence')
        for trial in range(3):
            for name in (names if trial%2==0 else list(reversed(names))):
                row=report['modes'][name]
                model.configure_tracking_acceleration(modes[name])
                # Warm each bucket and input branch before every timed trial.
                for batch,(_,mano) in zip(batches,cases):
                    prediction=model.infer(batch,include_mano=mano);del prediction
                model.stereo_feature_cache=StereoFeatureCache(512)
                torch.cuda.reset_peak_memory_stats();times=[]
                for batch,(_,mano) in zip(batches,cases):
                    torch.cuda.synchronize();start=time.perf_counter()
                    prediction=model.infer(batch,include_mano=mano)
                    torch.cuda.synchronize();times.append(time.perf_counter()-start);del prediction
                data=dict(seconds=times,total_seconds=sum(times),
                          tracking_seconds=sum(t for t,(_,m) in zip(times,cases) if m),
                          loop_seconds=sum(t for t,(_,m) in zip(times,cases) if not m),
                          peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                          reserved_gpu_bytes=torch.cuda.max_memory_reserved())
                row['trials'].append(data);row['stats']=model.tracking_acceleration_stats()
                row['median']={k:statistics.median(t[k] for t in row['trials']) for k in
                    ('total_seconds','tracking_seconds','loop_seconds','peak_gpu_bytes','reserved_gpu_bytes')}
                print('PAIRED_TRIAL',name,trial,json.dumps(data),flush=True)
                (out/'RESULT.json').write_text(json.dumps(report,indent=2))
    if not all(row.get('exact') and 'error' not in row for row in report['modes'].values()):
        raise AssertionError('CUDA inference equivalence failed')
    report['complete']=True
    (out/'RESULT.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
