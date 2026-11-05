"""Isolated real-sequence capture, fixed-factor replay and full-run validation."""
import argparse,json,sys,time,statistics
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def run(a):
    from stereohand.cli import make_sequence,load_config
    import stereohand.reconstruction as reconstruction
    c=load_config(a.config);c.update(ba_backend=a.backend,global_ba_policy=a.policy,
                                   hand_refinement=False,audit_factor_hashes=a.audit_hashes)
    if a.local_backend:c['local_ba_backend']=a.local_backend
    seq=make_sequence(c['sequence'])
    if a.frames:
        seq.frames=seq.frames[:a.frames];seq.timestamps=seq.timestamps[:a.frames];seq.source_ids=seq.source_ids[:a.frames]
    if a.capture:
        class Captured(Exception):pass
        def save(T,scale,K,E,factors,**kwargs):
            torch.save({'T':T.cpu(),'scale':scale.cpu(),'K':K.cpu(),'E':E.cpu(),
                        'factors':[(f.source,f.target,f.data.cpu()) for f in factors],
                        'kwargs':{k:v for k,v in kwargs.items() if k!='backend'}},a.capture)
            raise Captured()
        reconstruction.solve=save
        try:reconstruction.reconstruct(seq,c,a.output)
        except Captured:print('CAPTURE_COMPLETE',a.capture,flush=True)
    else:reconstruction.reconstruct(seq,c,a.output)


def replay(a):
    from stereohand.slam.dense_rig import Factor,solve
    from stereohand.slam.cuda_ba import extension
    extension();torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    p=torch.load(a.replay,weights_only=False);fs=[Factor(s,t,d.cuda()) for s,t,d in p['factors']]
    args=[p[k].cuda() for k in ('T','scale','K','E')]+[fs]
    out=Path(a.output);out.mkdir(exist_ok=False,parents=True);report={};results={}
    for backend in ('torch','cuda'):
        # Warm GPU kernels before timing; identical starting state every repeat.
        solve(*args,max_iters=2,backend=backend)
        runs=[]
        for repeat in range(3):
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            T,S,r=solve(*args,**p['kwargs'],backend=backend)
            torch.cuda.synchronize();r['wall_seconds']=time.perf_counter()-start
            r['peak_allocated_bytes']=torch.cuda.max_memory_allocated();runs.append(r)
            print(backend,repeat,r['wall_seconds'],r['cost_after'],r['converged'],flush=True)
        results[backend]=(T.cpu(),S.cpu());report[backend]={'runs':runs,'median_seconds':statistics.median(x['wall_seconds'] for x in runs)}
    A,SA=results['torch'];B,SB=results['cuda']
    report['comparison']={'speedup':report['torch']['median_seconds']/report['cuda']['median_seconds'],
        'max_pose_element_delta':float((A-B).abs().max()),'max_center_delta_mm':float(torch.linalg.vector_norm(A[:,:3,3]-B[:,:3,3],dim=1).max()*1000),
        'max_log_scale_delta':float((SA-SB).abs().max()),'observations':sum(len(f.data) for f in fs)}
    (out/'REPLAY.json').write_text(json.dumps(report,indent=2));print(json.dumps(report['comparison']),flush=True)


def score(a):
    p=Path(a.output);reference=Path(a.reference)
    with np.load(a.gt) as f:gt=f['gt_c2w']
    pred=np.load(p/'trajectory.npz')['camera_to_world'];ref=np.load(reference/'trajectory.npz')['camera_to_world']
    def fit(poses,scale=False):
        x=poses[:,:3,3];y=gt[:len(x),:3,3];xc=x-x.mean(0);yc=y-y.mean(0)
        u,s,vt=np.linalg.svd(xc.T@yc);d=np.eye(3);d[-1,-1]=np.linalg.det(vt.T@u.T)
        sc=(s*np.diag(d)).sum()/(xc**2).sum() if scale else 1
        aligned=sc*xc@(u@d@vt)+y.mean(0);e=np.linalg.norm(aligned-y,axis=1)
        return {'rmse_cm':float(np.sqrt(np.mean(e**2))*100),'p95_cm':float(np.percentile(e,95)*100),'max_cm':float(e.max()*100),'scale':float(sc)}
    def rows(root):return [json.loads(x) for x in (root/'windows.jsonl').read_text().splitlines()]
    def rpe(poses):
        truth=gt[:len(poses)];g=np.linalg.inv(truth[:-1])@truth[1:];q=np.linalg.inv(poses[:-1])@poses[1:]
        error=np.linalg.inv(g)@q;trans=np.linalg.norm(error[:,:3,3],axis=1)
        angles=np.arccos(np.clip((np.trace(error[:,:3,:3],axis1=1,axis2=2)-1)/2,-1,1))*180/np.pi
        return {'translation_rmse_cm':float(np.sqrt(np.mean(trans**2))*100),'rotation_rmse_deg':float(np.sqrt(np.mean(angles**2)))}
    w,rw=rows(p),rows(reference)
    result={'candidate':fit(pred),'baseline':fit(ref[:len(pred)]),'sim3_candidate':fit(pred,True),
        'rpe_candidate':rpe(pred),'rpe_baseline':rpe(ref[:len(pred)]),
        'same_keyframes':json.loads((p/'keyframes.json').read_text())==json.loads((reference/'keyframes.json').read_text()),
        'same_windows':[x['inference_frame_indices'] for x in w]==[x['inference_frame_indices'] for x in rw],
        'factor_hashes_match':all(x.get('factors_sha256') is not None for x in w) and [x['factors_sha256'] for x in w]==[x['factors_sha256'] for x in rw],
        'max_center_difference_mm':float(np.linalg.norm(pred[:,:3,3]-ref[:len(pred),:3,3],axis=1).max()*1000),
        'results':json.loads((p/'results.json').read_text())}
    result['quality_gate']=result['candidate']['rmse_cm']<=result['baseline']['rmse_cm']*1.02 and result['candidate']['p95_cm']<=result['baseline']['p95_cm']*1.05
    result['quality_gate'] &= all(result['rpe_candidate'][k]<=result['rpe_baseline'][k]*1.05+.01 for k in result['rpe_candidate'])
    with np.load(p/'hands_camera.npz') as hands, np.load(reference/'hands_camera.npz') as original, np.load(p/'hands_world.npz') as world:
        result['camera_hand_max_delta']=float(np.max(np.abs(hands['joints']-original['joints'][:len(pred)])))
        expected=np.einsum('fij,fskj->fski',pred[:,:3,:3],hands['joints'])+pred[:,:3,3][:,None,None]
        result['world_hand_export_consistent']=bool(np.allclose(expected,world['joints']))
        result['hand_validity_equal']=bool(np.array_equal(hands['valid'],original['valid'][:len(pred)]))
        result['quality_gate'] &= result['world_hand_export_consistent'] and result['hand_validity_equal']
    (p/'VALIDATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config');p.add_argument('--output',required=True);p.add_argument('--capture');p.add_argument('--replay');p.add_argument('--frames',type=int)
    p.add_argument('--backend',choices=['torch','cuda'],default='cuda');p.add_argument('--policy',choices=['keyframe','window_or_loop'],default='keyframe');p.add_argument('--audit-hashes',action='store_true')
    p.add_argument('--local-backend',choices=['torch','cuda'])
    p.add_argument('--reference');p.add_argument('--gt');a=p.parse_args()
    if a.replay:replay(a)
    elif a.reference:score(a)
    else:run(a)
