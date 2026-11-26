"""Reuse the InfiniHand optimizer, finite-loss filter, target builder and training engine."""
import argparse,json,os,sys
from pathlib import Path

def install(options):
 from .data import StereoCollate
 from infinihand.training import engine
 from .model import StereoHand
 engine.LingBotMapHand=StereoHand
 from infinihand.training import initialization
 def validate_stereo_initialization(cfg, **kwargs):
  for key in ('pi3_checkpoint','stereo_checkpoint','frontend_checkpoint'):
   if not options.get(key) or not Path(options[key]).is_file():raise FileNotFoundError(options.get(key,key))
  if cfg.resume_checkpoint or cfg.finetune_checkpoint or kwargs.get('resume_checkpoint') or kwargs.get('finetune_checkpoint'):
   raise ValueError('StereoHand exact resume has not been validated')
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

def validate_training_files(cfg, options):
    """Check local paths without constructing a model or reading dataset storage."""
    for key in ('pi3_repo', 'stereo_repo'):
        if not Path(options[key]).is_dir():
            raise FileNotFoundError(f'{key}: {options[key]}')
    for key in ('pi3_checkpoint', 'stereo_checkpoint', 'frontend_checkpoint', 'storage_config',
                'temporal_initial_model', 'temporal_initial_checkpoint'):
        value = options.get(key)
        required = key in ('pi3_checkpoint', 'stereo_checkpoint', 'frontend_checkpoint', 'storage_config')
        if (required or value) and not (value and Path(value).is_file()):
            raise FileNotFoundError(f'{key}: {value}')
    if options.get('temporal_initial_checkpoint') and not options.get('temporal_initial_model'):
        raise ValueError('temporal_initial_checkpoint requires its matching temporal_initial_model')
    for manifest in cfg.dataset_jsons:
        if not json.loads(Path(manifest).read_text()).get('scenes'):
            raise ValueError(f'No completed stereo scenes: {manifest}')


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Train StereoHand Mask or MANO from prepared stereo manifests')
    parser.add_argument('--config', required=True, help='Trainer YAML for one branch')
    parser.add_argument('--stereo-config', required=True, help='Companion stereo/backbone JSON')
    parser.add_argument('--check-config', action='store_true',
                        help='Check configs and local paths without initializing CUDA')
    args = parser.parse_args(argv)
    stereo_config = Path(args.stereo_config).resolve()
    options = json.loads(stereo_config.read_text())
    os.environ['STEREOHAND_CONFIG'] = str(stereo_config)
    storage_config = os.environ.setdefault('STEREOHAND_STORAGE_CONFIG', options['storage_config'])
    options['storage_config'] = storage_config
    engine = install(options)
    cfg = engine.load_config(args.config)
    if (cfg.train_camera_head_only or cfg.train_camera_scale_head_only
            or cfg.abs_pose_loss_weight or cfg.rel_pose_loss_weight
            or cfg.world_joints_loss_weight or cfg.world_mano_loss_weight):
        raise ValueError('StereoHand hand training uses left-camera supervision')
    if cfg.step_memory_enabled:
        raise ValueError('Pi3 multi-view interaction is not LingBot streaming memory')
    if (cfg.finetune_checkpoint or cfg.resume_checkpoint
            or os.environ.get('FINETUNE_CHECKPOINT', '').strip()
            or os.environ.get('RESUME_CHECKPOINT', '').strip()):
        raise ValueError('Use frontend or temporal initialization. Exact StereoHand resume is not validated.')
    validate_training_files(cfg, options)
    if args.check_config:
        print(json.dumps(dict(status='config_paths_valid', frames=cfg.num_views,
                              batch_size=cfg.batch_size, global_batch_size=cfg.global_batch_size,
                              train_steps=cfg.train_steps, coordinate='left camera',
                              stage='mano' if cfg.train_mano_modules_only else 'mask')))
        return
    old_argv = sys.argv
    try:
        sys.argv = [old_argv[0], '--config', args.config]
        engine.main()
    finally:
        sys.argv = old_argv


if __name__ == '__main__':
    main()
