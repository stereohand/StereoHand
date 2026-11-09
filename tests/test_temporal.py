import torch
from stereohand.temporal import temporal_terms


def example():
    B,T,H=1,5,2
    t=torch.tensor([[0.,.08,.2,.3,.45]],dtype=torch.float64)
    gt=torch.zeros(B,T,H,21,3);gt[...,2]=.5;gt[...,0]=t.float()[:,:,None,None]
    pred=gt.clone().requires_grad_()
    R=torch.eye(3).expand(B,T,H,15,3,3).clone().requires_grad_()
    beta=torch.zeros(B,T,H,10,requires_grad=True)
    out={'pred_keypoints_3d_camera':pred,'camera_output_space':'image_camera','pred_mano_params':{'hand_pose':R,'betas':beta}}
    valid=torch.ones(B,T,H,dtype=torch.bool)
    target={'timestamps_seconds':t,'timestamps_valid':torch.ones(B,T,dtype=torch.bool),'hand_valid':valid,'mano_valid':valid.clone(),'keypoints_3d_valid':valid.clone(),'keypoints_3d':gt,'mano_params':torch.zeros(B,T,H,61),'camera_poses':torch.eye(4).expand(B,T,4,4).clone(),'camera_trajectory_valid':torch.ones(B,T,dtype=torch.bool)}
    return out,target


def test_exact_motion_has_zero_loss_finite_gradients():
    out,target=example();terms,counts=temporal_terms(out,target,{})
    assert all(float(v)<1e-9 for v in terms.values())
    sum(terms.values()).backward()
    for x in [out['pred_keypoints_3d_camera'],out['pred_mano_params']['hand_pose'],out['pred_mano_params']['betas']]:assert torch.isfinite(x.grad).all()
    assert counts['mano_pairs']==8 and counts['mano_triples']==6


def test_missing_slot_breaks_triples_and_nan_labels_are_ignored():
    out,target=example();target['mano_valid'][:,2]=False;target['keypoints_3d'][:,2]=float('nan')
    terms,counts=temporal_terms(out,target,{})
    assert counts['mano_triples']==0
    assert all(torch.isfinite(v) for v in terms.values())
    sum(terms.values()).backward();assert torch.isfinite(out['pred_keypoints_3d_camera'].grad).all()


def test_predicted_missing_mask_does_not_disable_mano_loss():
    out,target=example()
    out['pred_hand_masks']=torch.zeros(1,5,2,8,8)
    with torch.no_grad():out['pred_keypoints_3d_camera'][:,2,:,0,2]+=.1
    terms,_=temporal_terms(out,target,{})
    assert terms['wrist_acceleration']>0


def test_camera_space_has_no_unsupervised_smoothing():
    out,target=example();target.pop('camera_poses')
    with torch.no_grad():out['pred_keypoints_3d_camera'][:,2,:,0,2]+=.2
    terms,_=temporal_terms(out,target,{})
    assert terms['wrist_acceleration']>0 and terms['excess_acceleration']==0


def test_bad_time_and_large_gaps_disable_pairs():
    out,target=example();target['timestamps_seconds']=torch.tensor([[0.,1.,2.,3.,4.]])
    terms,counts=temporal_terms(out,target,{})
    assert counts['mano_pairs']==0 and counts['mano_triples']==0


def test_identity_mask_warp_and_visibility_gradient():
    out,target=example();out.pop('pred_keypoints_3d_camera')
    p=torch.ones(1,5,2,4,4,requires_grad=True)*.8;p.retain_grad();out['pred_hand_masks']=p
    y,x=torch.meshgrid(torch.arange(4),torch.arange(4),indexing='ij')
    grid=torch.stack(((x+.5)/2-1,(y+.5)/2-1),-1).float()
    target['temporal_grids']=grid.expand(1,4,2,2,4,4,2)
    target['temporal_visibility']=torch.ones(1,4,2,2,4,4,dtype=torch.bool)
    terms,counts=temporal_terms(out,target,{})
    assert terms['mask_warp']==0 and counts['mask_pixels']==256
    terms['mask_warp'].backward();assert torch.isfinite(p.grad).all()


def test_stereo_views_not_time_axis():
    out,target=example();out['mano_selected_valid']=target['hand_valid'].clone()
    out['mano_selected_valid'][:,2,0]=False
    try:
        temporal_terms(out,target,{})
    except ValueError as e:
        assert 'random' in str(e)
    else:
        raise AssertionError('Expected random selection rejection')

def test_mask_missing_prediction_receives_gradient_only_where_visible():
    out,target=example();out.pop('pred_keypoints_3d_camera')
    p=torch.full((1,5,2,4,4),.8);p[:,2]=.1;p.requires_grad_();out['pred_hand_masks']=p
    y,x=torch.meshgrid(torch.arange(4),torch.arange(4),indexing='ij')
    grid=torch.stack(((x+.5)/2-1,(y+.5)/2-1),-1).float()
    target['temporal_grids']=grid.expand(1,4,2,2,4,4,2)
    visibility=torch.ones(1,4,2,2,4,4,dtype=torch.bool);visibility[...,0,:]=False
    target['temporal_visibility']=visibility
    terms,_=temporal_terms(out,target,{})
    terms['mask_warp'].backward()
    assert (p.grad[:,2,:,:, :][:,:,1:]<0).all()
    assert (p.grad[...,0,:]==0).all()


def test_raster_nearer_surface_wins():
    import numpy as np
    from stereohand.temporal_warp import raster
    K=np.eye(3);far=np.array([[0.,0.,2.],[6.,0.,2.],[0.,6.,2.]])
    near=far*.5
    vertices=np.concatenate((far,near))
    faces=np.array([[0,1,2],[3,4,5]])
    depth,face,bary=raster(vertices,faces,K,4,4)
    assert face[1,1]==1 and abs(depth[1,1]-1)<1e-6
    point=(vertices[faces[face[1,1]]]*bary[1,1,:,None]).sum(0)
    assert np.allclose(point[:2]/point[2],[1,1])


def test_per_sample_objective_includes_temporal_and_warmup():
    from dataclasses import fields
    from infinihand.training.losses import LingBotMapHandLossWeights
    from stereohand.temporal import TemporalHandLoss
    _,target=example()
    target={k:torch.cat([v,v],0) for k,v in target.items()}
    logits=torch.zeros(2,5,2,4,4);logits[:,2]=1.;logits.requires_grad_()
    out={'pred_hand_masks':logits.sigmoid(),'pred_hand_mask_logits':logits,'pred_hand_probability':logits.sigmoid().mean((-1,-2))}
    target['hand_masks']=torch.ones_like(logits);target['hand_mask_valid']=target['hand_valid']
    y,x=torch.meshgrid(torch.arange(4),torch.arange(4),indexing='ij')
    grid=torch.stack(((x+.5)/2-1,(y+.5)/2-1),-1).float()
    target['temporal_grids']=grid.expand(2,4,2,2,4,4,2)
    target['temporal_visibility']=torch.ones(2,4,2,2,4,4,dtype=torch.bool)
    weights={f.name:0. for f in fields(LingBotMapHandLossWeights)}
    weights.update(hand_mask_bce=1.,hand_mask_dice=1.,stage1_loss_weight=1.)
    fn=TemporalHandLoss(temporal_config={'weights':{'mano':{},'mask':{'mask_warp':.1}},'warmup_steps':100},bbox_loss_enabled=False,camera_hand_loss_enabled=False,**weights)
    base=fn(out,target)['objective'].detach()
    fn.temporal_step=100;result=fn(out,target)
    assert result['objective']>base
    assert torch.allclose(result['objective'],result['objective_per_sample'].mean())
    assert torch.allclose(result['objective']-base,result['temporal_mask_warp_weighted'])
    assert torch.allclose(result['objective'],result['loss_grouped_objective'])
    assert torch.allclose(result['temporal_total_weighted'],result['temporal_mask_warp_weighted'])
    result['objective'].backward();assert torch.isfinite(logits.grad).all()


if __name__ == "__main__":
    tests=[(k,v) for k,v in globals().items() if k.startswith("test_")]
    for name,test in tests:
        test();print("PASS",name,flush=True)
    print("PASSED",len(tests))
