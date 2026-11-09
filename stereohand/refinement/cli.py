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
    p={k:a[k] for k in ('valid','betas','hand_pose')}
    p.update(camera_joints=a['joints'],camera_vertices=a['vertices'],camera_global_orient=a['global_orient_camera'].squeeze(2),camera_translation=a['joints'][:,:,0])
    return p


def export(a,p,poses,path):
    camera={k:np.array(v,copy=True) for k,v in a.items()}
    camera.update(joints=p['camera_joints'],vertices=p['camera_vertices'],betas=p['betas'],hand_pose=p['hand_pose'],global_orient_camera=p['camera_global_orient'][:,:,None],wrist_translation_camera=p['camera_joints'][:,:,0])
    path.mkdir(exist_ok=False)
    np.savez_compressed(path/'hands_camera.npz',**camera)
    np.savez_compressed(path/'hands_world.npz',joints=transform_points(p['camera_joints'],poses),vertices=transform_points(p['camera_vertices'],poses),valid=p['valid'],betas=p['betas'],hand_pose=p['hand_pose'],global_orient=(poses[:,:3,:3][:,None]@p['camera_global_orient'])[:,:,None],wrist_translation=transform_points(p['camera_joints'],poses)[:,:,0],camera_to_world=poses,timestamps=a['timestamps'],source_frame_ids=a['source_frame_ids'],faces=a['faces'])


def hand_assets(cfg):
    if 'hand' in cfg['model']:hand=cfg['model']['hand']
    else:
        import yaml
        hand=yaml.safe_load(Path(cfg['model']['hand_config']).read_text())
    return hand.get('mano_model_path',str(Path(hand['wilor_root'])/'mano_data')),hand['wilor_root']


def refine_in_place(root,poses,modelpath,wilor_root,basis,*,backend='auto',frame_batch=128):
    """Preserve raw exports, write the selected beta+SG5 result as the default output."""
    root=Path(root);a=dict(np.load(root/'hands_camera.npz'));p=prediction_dict(a)
    q,report=refine_hands(p,a['timestamps'],modelpath,wilor_root=wilor_root,mano_left_basis=basis,backend=backend,frame_batch=frame_batch)
    temporary=root/'refined_export';export(a,q,poses,temporary)
    for name in ('hands_camera','hands_world'):
        (root/(name+'.npz')).rename(root/(name+'_raw.npz'))
        (temporary/(name+'.npz')).rename(root/(name+'.npz'))
    temporary.rmdir();(root/'POSTPROCESS.json').write_text(json.dumps(report,indent=2))
    return report


def run(config_path,prediction_root,output,ablation=False):
    from ..cli import load_config,make_sequence
    cfg=load_config(config_path);sequence=make_sequence(cfg['sequence']);root=Path(prediction_root);out=Path(output)
    out.mkdir(exist_ok=False)
    raw_path=root/'hands_camera_raw.npz'
    if not raw_path.exists():raw_path=root/'hands_camera.npz'
    a=dict(np.load(raw_path));p=prediction_dict(a);poses=np.load(root/'trajectory.npz')['camera_to_world']
    if not np.array_equal(a['source_frame_ids'],sequence.source_ids):raise ValueError('Prediction/input frame IDs differ')
    modelpath,wilor_root=hand_assets(cfg);kw=dict(wilor_root=wilor_root,mano_left_basis=sequence.basis,
        backend=cfg.get('hand_refinement_backend','auto'),frame_batch=cfg.get('hand_refinement_frame_batch',128))
    reports={};started=time.monotonic();export(a,p,poses,out/'raw')
    cases=[('beta',True,False),('sg5',False,True),('beta_sg5',True,True)] if ablation else [('beta_sg5',True,True)]
    for name,fix,smooth in cases:
        q,report=refine_hands(p,a['timestamps'],modelpath,fix_shape=fix,smooth=smooth,**kw)
        export(a,q,poses,out/name);reports[name]=report
        print('POSTPROCESS',name,report['seconds'],flush=True)
    result={'complete':True,'method':'whole-sequence beta + SG5','joint_lsp':False,'mano_left_basis':sequence.basis,'camera_trajectory_unchanged':True,'gt_used':False,'seconds':time.monotonic()-started,'reports':reports}
    (out/'SUCCESS.json').write_text(json.dumps(result,indent=2));return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--prediction',required=True);p.add_argument('--output',required=True);p.add_argument('--ablation',action='store_true');a=p.parse_args()
    run(a.config,a.prediction,a.output,a.ablation)

if __name__=='__main__':main()
