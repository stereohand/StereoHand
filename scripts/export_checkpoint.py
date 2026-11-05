"""Merge the recorded complete initialization and a partial training checkpoint."""
import argparse,sys,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import stereohand
from infinihand.training.checkpoint_utils import extract_model_state,load_checkpoint_payload,atomic_torch_save
p=argparse.ArgumentParser();p.add_argument('--initial',required=True);p.add_argument('--trained',required=True);p.add_argument('--output',required=True);a=p.parse_args()
if Path(a.output).exists():raise FileExistsError(a.output)
base=dict(extract_model_state(load_checkpoint_payload(a.initial)));trained=extract_model_state(load_checkpoint_payload(a.trained))
if not any(k.startswith('stereo_fusion.') for k in trained):raise ValueError('Not a StereoHand fusion checkpoint')
for key,value in trained.items():
 if key not in base or value.shape!=base[key].shape:raise ValueError('Checkpoint mismatch: '+key)
 if value.is_floating_point() and not torch.isfinite(value).all():raise ValueError('Nonfinite tensor: '+key)
base.update(trained);atomic_torch_save(base,Path(a.output));print(a.output)
