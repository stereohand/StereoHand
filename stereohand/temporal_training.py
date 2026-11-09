"""Scoped integration with the existing trainer and per-sample outlier filter."""
import json
from pathlib import Path
from .temporal import TemporalHandLoss
from .temporal_warp import make_warps


def install_temporal(engine, options):
    config=options.get('temporal_loss')
    if not config or not config.get('enabled', False):return
    if config.get('weights_file'):
        config=dict(config,weights=json.loads(Path(config['weights_file']).read_text())['weights'])
    original=engine.build_training_target
    original_loader=engine.load_config
    def load_config(path):
        cfg=original_loader(path)
        if cfg.mano_random_valid_hand:
            raise ValueError('Temporal training requires mano_random_valid_hand=false')
        return cfg
    def target_builder(batch,cfg):
        target,other=original(batch,cfg)
        for key in ('camera_poses','camera_trajectory_valid'):
            if key in batch:target[key]=batch[key]
        if 'timestamps_seconds' not in target or 'timestamps_valid' not in target:
            raise ValueError('Temporal training requires recorded timestamps; no implicit FPS fallback')
        if config['weights']['mask'].get('mask_warp',0) and 'hand_masks' in target:
            target['temporal_grids'],target['temporal_visibility']=make_warps(target,batch['mano_left_basis_b'],config)
        return target,other
    engine.load_config=load_config
    engine.build_training_target=target_builder
    engine.LingBotMapHandLoss=lambda *args,**kwargs:TemporalHandLoss(*args,temporal_config=config,**kwargs)
