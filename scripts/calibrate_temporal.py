"""Measure temporal/base gradient ratios on real training clips; no weight updates."""
import argparse, ast, inspect, json, os, time
from pathlib import Path
from dataclasses import fields
import numpy as np
from itertools import islice
import torch


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True);parser.add_argument('--stereo-config',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--batches',type=int,default=3)
    parser.add_argument('--coverage-all',action='store_true',help='batches per dataset instead of random mixed batches')
    args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    os.environ['STEREOHAND_CONFIG']=args.stereo_config
    options=json.loads(Path(args.stereo_config).read_text())
    os.environ['STEREOHAND_STORAGE_CONFIG']=options['storage_config']
    from stereohand.train import install
    from stereohand.model import StereoHand
    from infinihand.models.lingbotmap_hand_v6 import LingBotMapHandConfig
    from infinihand.training.data.training_profiles import training_task
    engine=install(options);cfg=engine.load_config(args.config)
    torch.set_num_threads(4);torch.manual_seed(123);np.random.seed(123)
    import torch.distributed as dist
    dist.init_process_group('gloo',init_method='file://'+str((out/'dist_init').resolve()),rank=0,world_size=1)
    def batches():
        import copy
        manifests=cfg.dataset_jsons if args.coverage_all else [None]
        for ds_index,manifest in enumerate(manifests):
            part=copy.deepcopy(cfg)
            if manifest:
                name=json.loads(Path(manifest).read_text())['dataset_name']
                part.dataset_jsons=[manifest]
                part.sampling_weights={part.dataset_sampling_version:{name:1}}
                part.seed=cfg.seed+ds_index
            loader=engine.build_loader(part)
            yield from islice(loader, args.batches)
    names={f.name for f in fields(LingBotMapHandConfig)}
    model=StereoHand(LingBotMapHandConfig(**{k:v for k,v in vars(cfg).items() if k in names}, mano_model_path=str(Path(cfg.wilor_root)/'mano_data')),options).cuda()
    stage=training_task(cfg)
    roots=engine.MANO_ONLY_ROOTS if stage=='mano' else engine.PROBABILITY_MASK_ONLY_ROOTS
    model.requires_grad_(False)
    for name in roots:getattr(model,name).requires_grad_(True)
    for name,module in model.named_children():module.train(name in roots)
    # Use exactly the production criterion arguments, including all frame losses.
    tree=ast.parse(inspect.getsource(engine))
    expression=next(n.value for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='loss_fn' for t in n.targets))
    loss_fn=eval(compile(ast.Expression(expression),'<production-loss>','eval'),{'LingBotMapHandLoss':engine.LingBotMapHandLoss,'cfg':cfg,'device':'cuda'})
    loss_fn.temporal_step=100000
    # Same shared trainable representation for each term and the frame objective.
    anchor=[p for p in model.stereo_fusion.parameters() if p.requires_grad]
    def norm(value):
        grads=torch.autograd.grad(value,anchor,retain_graph=True,allow_unused=True)
        return float(torch.sqrt(sum((g.float().square().sum() for g in grads if g is not None),value.new_zeros(()))).detach())
    ratios={'beta':.015,'wrist_velocity':.02,'wrist_acceleration':.02,'joint_velocity':.025,'rotation':.015,'excess_acceleration':.005} if stage=='mano' else {'mask_warp':.1}
    rows=[]
    for index,batch in enumerate(batches()):
        started=time.monotonic();batch=engine.move_tensors(batch,torch.device('cuda'))
        target,_=engine.build_training_target(batch,cfg)
        model.zero_grad(set_to_none=True)
        prediction=model(batch['images'],heads=stage,gt_hand_boxes=target.get('hand_boxes'),gt_hand_valid=target['hand_valid'],mano_left_basis_b=batch.get('mano_left_basis_b'),mano_training_selection=False,use_gt_boxes=True,intrinsics=batch['intrinsics'].float(),**{k:batch[k] for k in ('right_images','right_intrinsics','T_right_from_left','right_support') if k in batch})
        # Compute raw terms at zero ramp, so objective is the exact frame baseline.
        loss_fn.temporal_step=0
        losses=loss_fn(prediction,target)
        base=losses['objective'];base_norm=norm(base)
        terms=loss_fn.last_temporal_graph
        row={'batch':index,'dataset':batch.get('dataset_name'),'scene':batch.get('seq_name'),'frame_ids':batch['ids'].cpu().tolist(),'N':int(batch['images'].shape[1]),'frame_loss':float(base.detach()),'frame_gradient_norm':base_norm,'terms':{},'counts':{k:float(v) for k,v in losses.items() if k.startswith('temporal_count')}}
        weights={}
        for name,fraction in ratios.items():
            value=terms[name];g=norm(value)
            weight=fraction*base_norm/g if g>1e-10 and base_norm>1e-10 else None
            row['terms'][name]={'loss':float(value.detach()),'gradient_norm':g,'gradient_budget':fraction,'suggested_weight':weight}
            weights[name]=weight or 0.
        objective=base+sum(terms[k]*v for k,v in weights.items())
        objective.backward()
        grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        row['backward_finite']=bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)
        if not row['backward_finite']:raise RuntimeError('Nonfinite backward')
        row['seconds']=time.monotonic()-started
        rows.append(row);(out/'progress.json').write_text(json.dumps(rows,indent=2))
        print(json.dumps(row),flush=True)
        del prediction,target,losses,base,terms,objective,grads,batch
        model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    weights={}
    for name in ratios:
        measured=[r['terms'][name]['suggested_weight'] for r in rows if r['terms'][name]['suggested_weight'] is not None]
        if not measured:raise RuntimeError('No valid calibration samples for '+name)
        weights[name]=float(np.median(measured))
    # Bound the sum of individual temporal gradient norms on the calibration set.
    # This is a conservative upper bound on the combined gradient, not a guarantee on unseen clips.
    sums=[sum(weights[k]*v['gradient_norm']/r['frame_gradient_norm'] for k,v in r['terms'].items()) for r in rows]
    safety_scale=min(1.,.1/max(sums))
    unscaled=dict(weights);weights={k:v*safety_scale for k,v in weights.items()}
    report={'complete':True,'stage':stage,'weights':weights,'median_weights_before_cap':unscaled,'calibration_safety_scale':safety_scale,'fixed_weight_gradient_upper_bounds':[x*safety_scale for x in sums],'rows':rows,'gradient_reference':'all trainable stereo_fusion parameters','initial_checkpoint':options['temporal_initial_checkpoint'],'weights_updated':False,'validation':'finite real forward/backward, no quality claim'}
    (out/'CALIBRATION.json').write_text(json.dumps(report,indent=2)+'\n')
    dist.destroy_process_group()

if __name__=='__main__':main()
