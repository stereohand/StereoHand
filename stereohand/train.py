"""Reuse the InfiniHand optimizer, finite-loss filter, target builder and training engine."""
import argparse,json,os,sys
from pathlib import Path
from .data import StereoCollate

def install(options):
 from infinihand.training import engine
 from .model import StereoHand
 engine.LingBotMapHand=StereoHand
 from infinihand.training import initialization
 def validate_stereo_initialization(cfg, **kwargs):
  for key in ('pi3_checkpoint','stereo_checkpoint','frontend_checkpoint'):
   if not options.get(key) or not Path(options[key]).is_file():raise FileNotFoundError(options.get(key,key))
  if cfg.resume_checkpoint or cfg.finetune_checkpoint:raise ValueError('StereoHand exact resume has not been validated')
 initialization.validate_initialization=validate_stereo_initialization
 build=engine.build_loader
 def loader(cfg):
  from torch.utils.data import DataLoader
  from .sampling import VariableLengthBatchSampler,seed_stereo_worker
  from functools import partial
  import torch.distributed as dist
  result=build(cfg)
  batch_sampler=result.batch_sampler
  variable=options.get('random_num_views')
  if variable:
   low,high=map(int,variable)
   if cfg.num_views!=high:raise ValueError('num_views must equal maximum random N')
   result.dataset.fixed_num_images=-1
   batch_sampler=VariableLengthBatchSampler(batch_sampler,low,high,cfg.seed)
  for dataset in result.dataset.base_dataset.datasets:
   dataset.view_sampler_cfg['window_span_multiplier']=options.get('window_span_multiplier',[1,4])
  return DataLoader(result.dataset,batch_sampler=batch_sampler,
    num_workers=result.num_workers,pin_memory=True,
    collate_fn=StereoCollate(result.collate_fn,cfg.dataset_jsons,options.get('io_threads',4)),
    worker_init_fn=partial(seed_stereo_worker,seed=cfg.seed,rank=dist.get_rank() if dist.is_initialized() else 0),persistent_workers=result.num_workers>0,
    **({'multiprocessing_context':'spawn','prefetch_factor':2} if result.num_workers else {}))
 engine.build_loader=loader
 if options.get("random_num_views"):
  from .sampling import synchronized_fetch
  engine.fetch_hand_batch_with_retry=synchronized_fetch
 for name in ('PROBABILITY_MASK_ONLY_ROOTS','DETECTION_ONLY_ROOTS','MANO_ONLY_ROOTS'):
  value=getattr(engine,name);setattr(engine,name,tuple(value)+('stereo_fusion',))
 from .temporal_training import install_temporal
 install_temporal(engine, options)
 return engine

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--stereo-config',required=True);p.add_argument('--check-config',action='store_true');args=p.parse_args()
 os.environ['STEREOHAND_CONFIG']=str(Path(args.stereo_config).resolve());opt=json.loads(Path(args.stereo_config).read_text())
 os.environ.setdefault('STEREOHAND_STORAGE_CONFIG',opt['storage_config'])
 engine=install(opt);cfg=engine.load_config(args.config)
 if cfg.train_camera_head_only or cfg.train_camera_scale_head_only or cfg.abs_pose_loss_weight or cfg.rel_pose_loss_weight or cfg.world_joints_loss_weight or cfg.world_mano_loss_weight:raise ValueError('Initial StereoHand uses left camera supervision; camera/world training requires a separate design')
 if cfg.step_memory_enabled:raise ValueError('Pi3 multi-view interaction is not LingBot streaming memory')
 if cfg.finetune_checkpoint or cfg.resume_checkpoint:raise ValueError('Use frontend_checkpoint for InfiniHand initialization. Exact StereoHand resume is not yet validated.')
 for k in ('pi3_repo','pi3_checkpoint','stereo_repo','stereo_checkpoint','storage_config'):
  if not Path(opt[k]).exists():raise FileNotFoundError(opt[k])
 for m in cfg.dataset_jsons:
  d=json.loads(Path(m).read_text())
  if not d['scenes']:raise ValueError('No completed stereo scenes: '+m)
 if args.check_config:print(json.dumps(dict(status='config_paths_valid',frames=cfg.num_views,batch_size=cfg.batch_size,coordinate='left camera',stage='mano' if cfg.train_mano_modules_only else 'mask')));return
 sys.argv=[sys.argv[0],'--config',args.config];engine.main()
if __name__=='__main__':main()
