"""Hand-only checkpoint debugging on prepared manifest batches (no SLAM).

For full sequence reconstruction with local/global BA, use stereohand.cli.
"""
import argparse,json,os
from dataclasses import fields
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--config',required=True)
 p.add_argument('--stereo-config',required=True)
 p.add_argument('--checkpoint',required=True,help='Complete StereoHand model state, including trained fusion')
 p.add_argument('--output',required=True)
 p.add_argument('--batches',type=int,default=1)
 a=p.parse_args()
 import torch
 from .model import StereoHand
 from .data import StereoLoader
 from infinihand.models.lingbotmap_hand_v6 import LingBotMapHandConfig
 from infinihand.training import engine
 from infinihand.training.checkpoint_utils import load_checkpoint_payload,extract_model_state
 options=json.loads(Path(a.stereo_config).read_text());os.environ['STEREOHAND_STORAGE_CONFIG']=options['storage_config'];cfg=engine.load_config(a.config)
 names={f.name for f in fields(LingBotMapHandConfig)}
 values={k:v for k,v in vars(cfg).items() if k in names};values['mano_model_path']=str(Path(cfg.wilor_root)/'mano_data')
 model=StereoHand(LingBotMapHandConfig(**values),options)
 state=extract_model_state(load_checkpoint_payload(a.checkpoint))
 if not any(k.startswith('stereo_fusion.') for k in state):raise ValueError('Checkpoint contains no trained stereo fusion')
 model.load_state_dict(state,strict=True);model.cuda().eval()
 loader=StereoLoader(engine.build_loader(cfg),cfg.dataset_jsons);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 with torch.no_grad():
  for i,batch in enumerate(loader):
   if i>=a.batches:break
   batch=engine.move_tensors(batch,torch.device('cuda'))
   prediction=model(batch['images'],right_images=batch['right_images'],right_intrinsics=batch['right_intrinsics'],T_right_from_left=batch['T_right_from_left'],right_support=batch['right_support'],intrinsics=batch['intrinsics'],heads='all',use_gt_boxes=False,mano_left_basis_b=batch.get('mano_left_basis_b'))
   tensors={k:v.detach().cpu() for k,v in prediction.items() if torch.is_tensor(v) and (k.startswith('pred_') or k=='stereo_reliable_fraction')}
   tensors['source_frame_ids']=batch['source_frame_ids'].cpu();tensors['seq_name']=batch['seq_name']
   torch.save(tensors,out/f'batch_{i:05d}.pt')
if __name__=='__main__':main()
