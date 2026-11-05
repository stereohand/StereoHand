"""Controlled offline refinement, preserving the original SLAM trajectory."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .postprocess import refine_hands
from .shape import stabilize_prediction
from ..hand_results import transform_points


def prediction_dict(a):
    p={k:a[k] for k in ('valid','betas','hand_pose','pred_keypoints_2d','mano_virtual_rotations','mano_crop_intrinsics','lsp_valid_mask')}
    p.update(camera_joints=a['joints'],camera_vertices=a['vertices'],camera_global_orient=a['global_orient_camera'].squeeze(2),camera_translation=a['joints'][:,:,0])
    return p


def export(a,p,poses,path):
    camera={k:np.array(v,copy=True) for k,v in a.items()}
    camera.update(joints=p['camera_joints'],vertices=p['camera_vertices'],betas=p['betas'],hand_pose=p['hand_pose'],global_orient_camera=p['camera_global_orient'][:,:,None],wrist_translation_camera=p['camera_joints'][:,:,0])
    path.mkdir(exist_ok=False)
    np.savez_compressed(path/'hands_camera.npz',**camera)
    np.savez_compressed(path/'hands_world.npz',joints=transform_points(p['camera_joints'],poses),vertices=transform_points(p['camera_vertices'],poses),valid=p['valid'],betas=p['betas'],hand_pose=p['hand_pose'],global_orient=(poses[:,:3,:3][:,None]@p['camera_global_orient'])[:,:,None],wrist_translation=transform_points(p['camera_joints'],poses)[:,:,0],camera_to_world=poses,timestamps=a['timestamps'],source_frame_ids=a['source_frame_ids'],faces=a['faces'])


def run(config_path,prediction_root,output,ablation=False,lambda_fp=.5):
    from ..cli import load_config,make_sequence
    cfg=load_config(config_path);sequence=make_sequence(cfg['sequence']);root=Path(prediction_root);out=Path(output)
    out.mkdir(exist_ok=False)
    a=dict(np.load(root/'hands_camera.npz'));p=prediction_dict(a);poses=np.load(root/'trajectory.npz')['camera_to_world']
    if not np.array_equal(a['source_frame_ids'],sequence.source_ids):raise ValueError('Prediction/input frame IDs differ')
    K=np.concatenate([sequence.batch([i])['intrinsics'][0].numpy() for i in range(len(sequence))])
    if 'hand' in cfg['model']:hand=cfg['model']['hand']
    else:
        import yaml
        hand=yaml.safe_load(Path(cfg['model']['hand_config']).read_text())
    kw=dict(wilor_root=hand['wilor_root'],mano_left_basis=sequence.basis)
    modelpath=hand.get('mano_model_path',str(Path(hand['wilor_root'])/'mano_data'))
    reports={};started=time.monotonic()
    export(a,p,poses,out/'raw')
    if ablation:
        tick=time.monotonic();q,_,_,r=stabilize_prediction(p,modelpath,**kw)
        reports['beta']={'shape':r,'seconds':time.monotonic()-tick};export(a,q,poses,out/'beta')
        for name,fix,depth,smooth in [('lsp',False,True,False),('sg5',False,False,True),('beta_lsp',True,True,False)]:
            q,r=refine_hands(p,K,a['mask'],a['timestamps'],modelpath,lambda_fp=lambda_fp,fix_shape=fix,refine_depth=depth,smooth=smooth,**kw)
            export(a,q,poses,out/name);reports[name]=r
            (out/'progress.json').write_text(json.dumps({'complete_case':name,'seconds':time.monotonic()-started}))
            print('POSTPROCESS',name,r['seconds'],flush=True)
        # Apply only SG5 to the exact beta+LSP result; do not repeat the depth search.
        q,sg=refine_hands(q,K,a['mask'],a['timestamps'],modelpath,lambda_fp=lambda_fp,fix_shape=False,refine_depth=False,smooth=True,**kw)
        r=dict(reports['beta_lsp']);r.update(order=r['order']+sg['order'],smoothing_seconds=sg['seconds'],seconds=r['seconds']+sg['seconds'],reused_beta_lsp_condition=True)
        export(a,q,poses,out/'all');reports['all']=r
    else:
        q,r=refine_hands(p,K,a['mask'],a['timestamps'],modelpath,lambda_fp=lambda_fp,**kw)
        export(a,q,poses,out/'all');reports['all']=r
    result={'complete':True,'source_commit':'d95dd6c3de1fcf53d94dc36ba48871fd51b8dc9b','mano_left_basis':sequence.basis,'lambda_fp':lambda_fp,'camera_trajectory_unchanged':True,'gt_used':False,'seconds':time.monotonic()-started,'reports':reports}
    (out/'SUCCESS.json').write_text(json.dumps(result,indent=2));return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--prediction',required=True);p.add_argument('--output',required=True);p.add_argument('--ablation',action='store_true');p.add_argument('--lambda-fp',type=float,default=.5);a=p.parse_args()
    run(a.config,a.prediction,a.output,a.ablation,a.lambda_fp)

if __name__=='__main__':main()
