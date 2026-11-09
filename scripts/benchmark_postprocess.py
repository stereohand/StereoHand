"""CPU/CUDA parity and wall timing on the same saved camera-space predictions."""
import argparse
import json
import statistics
import time
from pathlib import Path
import numpy as np
import torch
from stereohand.cli import load_config
from stereohand.refinement.cli import hand_assets,prediction_dict
from stereohand.refinement.postprocess import refine_hands
from stereohand.hand_results import transform_points


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--prediction',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--repeats',type=int,default=3)
    a=p.parse_args();assert a.repeats>0
    cfg=load_config(a.config);model,wilor=hand_assets(cfg)
    archive=dict(np.load(a.prediction/'hands_camera_raw.npz'))
    pred=prediction_dict(archive);times=archive['timestamps']
    poses=np.load(a.prediction/'trajectory.npz')['camera_to_world']
    kw=dict(wilor_root=wilor,mano_left_basis=cfg['sequence']['mano_left_basis'])
    result=dict(frames=len(times),valid_hands=int(pred['valid'].sum()),device=torch.cuda.get_device_name(),
        timing_boundary='includes model load, upload, shape estimation, smoothing, decode, download; excludes archive I/O',cases={})
    for case,fix,smooth in [('beta_sg5',True,True),('beta',True,False),('sg5',False,True),('raw',False,False)]:
        samples={b:[] for b in ('cpu','cuda')};outputs={};reports={}
        for repeat in range(a.repeats+1):
            for b in (('cpu','cuda') if repeat%2==0 else ('cuda','cpu')):
                torch.cuda.synchronize();start=time.perf_counter()
                out,report=refine_hands(pred,times,model,fix_shape=fix,smooth=smooth,backend=b,**kw)
                torch.cuda.synchronize();elapsed=time.perf_counter()-start
                if repeat:samples[b].append(elapsed)
                outputs[b]=out;reports[b]=report
        deltas={}
        for key,old in outputs['cpu'].items():
            new=outputs['cuda'][key]
            assert old.shape==new.shape and old.dtype==new.dtype,key
            if old.dtype.kind in 'fc':
                np.testing.assert_allclose(new,old,atol=2e-6,rtol=0,equal_nan=True,err_msg=key)
                deltas[key]=float(np.nanmax(np.abs(new-old)))
            else:assert np.array_equal(old,new),key
            np.testing.assert_array_equal(new[~pred['valid']],pred[key][~pred['valid']])
        for key in ('camera_joints','camera_vertices'):
            ca=transform_points(outputs['cpu'][key],poses);ga=transform_points(outputs['cuda'][key],poses)
            np.testing.assert_allclose(ca,ga,atol=2e-6,rtol=0,equal_nan=True)
        medians={b:statistics.median(values) for b,values in samples.items()}
        result['cases'][case]=dict(seconds=samples,median_seconds=medians,speedup=medians['cpu']/medians['cuda'],
            max_abs_errors=deltas,reports=reports,passed=True)
        print(case,json.dumps(medians),'speedup',result['cases'][case]['speedup'],flush=True)
    # No-detection clips and single-frame segments must preserve all slots.
    for n in (1,len(times)):
        empty={k:v[:n].copy() for k,v in pred.items()};empty['valid'][:]=False
        out,_=refine_hands(empty,times[:n],model,backend='cuda',**kw)
        for k in empty:np.testing.assert_array_equal(out[k],empty[k])
    result['complete']=True
    a.output.write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
