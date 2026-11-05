"""Validate integer CUDA fusion and benchmark the complete eligibility path."""
import json
from pathlib import Path
import statistics
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stereohand.slam.cuda_coverage import counts,extension
from stereohand.slam.history_keyframes import coverage_counts
from stereohand.slam.settings import BASE,base_keep,gate_key


def reference(item, source, target, w, spec):
    uv=item['data'][:,3:5].long();ti=uv[:,1]*w+uv[:,0]
    keep=base_keep(item['flags'],spec)&item['stereo_gates'][gate_key(spec)]
    keep &= ~source[item['source_index']] & ~target[ti]
    return coverage_counts(ti,keep,len(source))


def make(n,w=518,h=378,mode='random'):
    torch.manual_seed(n+123)
    p=h*w;raw=torch.zeros((n,7),device='cuda')
    ix=torch.randint(p,(n,),device='cuda')
    if mode=='duplicates':ix.fill_(p//2)
    raw[:,3]=ix%w;raw[:,4]=ix//w
    if mode=='fractional':raw[:,3]+=.25;raw[:,4]+=.25
    flags=torch.randint(64,(n,),device='cuda',dtype=torch.uint8)
    source=torch.rand(p,device='cuda')<.2;target=torch.rand(p,device='cuda')<.2
    stereo=torch.rand(n,device='cuda')>.1
    if mode in ('all','duplicates'):
        source.fill_(False);target.fill_(False);flags.fill_(63);stereo.fill_(True)
    if mode=='none':stereo.fill_(False)
    spec=dict(BASE,hand=False)
    item=dict(data=raw,source_index=torch.randint(p,(n,),device='cuda'),flags=flags,
              stereo_gates={gate_key(spec):stereo})
    return item,source,target,w,spec


def main():
    extension();torch.set_num_threads(4)
    cases=[]
    for n in (0,1,255,256,257,4096,195804):
        for mode in ('random','duplicates','all','none','fractional'):
            item,source,target,w,spec=make(n,mode=mode)
            expected=reference(item,source,target,w,spec)
            actual=counts(item,source,target,w,spec).tolist()
            assert expected==actual,(n,mode,expected,actual)
            for hand,dilation in ((True,False),(True,True)):
                s=dict(spec,hand=hand,dilation=dilation)
                item['stereo_gates'][gate_key(s)]=item['stereo_gates'][gate_key(spec)]
                assert reference(item,source,target,w,s)==counts(item,source,target,w,s).tolist()
            cases.append(dict(n=n,mode=mode,passed=True))
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        args=make(195804,mode='all');expected=reference(*args);actual=counts(*args).tolist()
        assert expected==actual
    samples={}
    for mode in ('random','all','duplicates'):
        args=make(195804,mode=mode)
        fns={'torch':lambda:reference(*args),'cuda':lambda:counts(*args).tolist()}
        for fn in fns.values():
            for _ in range(20):fn()
        timings={k:[] for k in fns}
        for r in range(7):
            for name in (['torch','cuda'] if r%2==0 else ['cuda','torch']):
                torch.cuda.synchronize();start=time.perf_counter()
                for _ in range(50):fns[name]()
                torch.cuda.synchronize();timings[name].append((time.perf_counter()-start)/50)
        medians={k:statistics.median(v) for k,v in timings.items()}
        samples[mode]=dict(samples_seconds=timings,median_seconds=medians,speedup=medians['torch']/medians['cuda'])
        print('CUDA_COVERAGE_BENCHMARK',mode,medians,flush=True)
    report=dict(passed=True,gpu=torch.cuda.get_device_name(),operator='C++/CUDA integer eligibility + occupancy + counts',
                cases=cases,spec_variants_per_case=3,nondefault_stream_pass=True,benchmarks=samples,
                end_to_end_speedup_claim=False)
    root=Path(__file__).resolve().parents[1]/'reports';root.mkdir(exist_ok=True)
    (root/'CUDA_COVERAGE.json').write_text(json.dumps(report,indent=2))
    print('CUDA_COVERAGE_PASS',flush=True)


if __name__=='__main__':main()
