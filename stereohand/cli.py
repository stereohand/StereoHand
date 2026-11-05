"""Unified hand and camera reconstruction command."""
import argparse
import json
import os
from pathlib import Path


def load_config(path):
    path=Path(path).resolve()
    value=json.loads(os.path.expandvars(path.read_text()))
    path_keys={'hand_config','backbone_config','runtime_deps','mask_initial','mask_checkpoint',
               'mano_initial','mano_checkpoint','matching_checkpoint','inference_cache','dinov2_repo','salad_checkpoint',
               'motion_cache','manifest','storage_config','pi3_repo','pi3_checkpoint','stereo_repo',
               'stereo_checkpoint','lingbotmap_root','wilor_root','wilor_cfg','wilor_ckpt','mano_model_path'}
    def resolve(obj):
        if isinstance(obj,dict):
            for key,v in obj.items():
                if key in path_keys and isinstance(v,str) and v:
                    q=Path(v).expanduser()
                    obj[key]=str(q if q.is_absolute() else path.parent/q)
                else:resolve(v)
    resolve(value)
    return value


def make_sequence(spec):
    from .sequence import LocalSequence,PreparedSequence
    kind=spec.get('adapter','local')
    if kind=='local':return LocalSequence(spec['manifest'])
    if kind=='prepared':
        return PreparedSequence(spec['manifest'],spec['dataset'],spec['scene'],spec['storage_config'],spec['mano_left_basis'])
    raise ValueError(f'Unknown sequence adapter {kind}')


def main():
    parser=argparse.ArgumentParser(description='StereoHand: synchronized stereo to MANO and SLAM v1')
    parser.add_argument('--config',required=True,help='JSON model and sequence configuration')
    parser.add_argument('--output',required=True,help='New output directory')
    parser.add_argument('--render',action='store_true',help='Render calibrated left/right overlays')
    args=parser.parse_args()
    config=load_config(args.config)
    from .reconstruction import reconstruct
    seq=make_sequence(config['sequence'])
    reconstruct(seq,config,args.output)
    if args.render:
        from .visualization import render
        render(seq,args.output)


if __name__=='__main__':main()
