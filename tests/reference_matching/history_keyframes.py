"""Current online coverage selector, isolated from BA observation filtering."""
import torch
from .fast_matching import prepare
from .settings import base_keep,gate_key

class OnlineKeyframes:
    def __init__(self,config,threshold):
        from .third_party.projection import compute_idx_i2j_batched
        self.project=compute_idx_i2j_batched;self.threshold=threshold
        self.masks={}

    @torch.no_grad()
    def decide(self,ids,pred,data,batch,spec,nh=1):
        h,w=pred['image_hw'];self.masks.setdefault(ids[0],torch.zeros(2,h*w,dtype=torch.bool,device=pred['desc'].device));desc=prepare(pred['desc']);pts=pred['points_gt_k'];poses=pred['camera_poses'];Ks=pred['K']
        world=torch.einsum('nehwc,neac->nehwa',pts,poses[:,:,:3,:3])+poses[:,:,None,None,:3,3]
        by={(x['source'],x['target']):x for x in batch['factors']}
        decisions=[];refidx=0
        for j in range(nh,len(ids)):
            dynamic=[]
            for eye in (0,1):
                idx,valid=self.project(world[j,eye].reshape(1,-1,3),poses[refidx,eye][None],Ks[refidx,eye],h,w)
                valid &= pred['points_gt_k_valid'][j,eye].reshape(1,-1)
                if eye:valid &= data['right_support'][0,j,0].cuda().reshape(1,-1)
                ds=desc[j,eye].reshape(-1,desc.shape[-1]);dt=desc[refidx,eye].reshape(-1,desc.shape[-1])
                score=(ds*dt[idx[0]]).sum(-1);dynamic.append(valid[0]&(score<.6))
            self.masks[ids[j]]=torch.stack(dynamic)
            item=by[2*refidx,2*j];raw=item['data'];uv=raw[:,3:5].long();ti=uv[:,1]*w+uv[:,0]
            keep=base_keep(item['flags'],spec)&item['stereo_gates'][gate_key(spec)]
            keep &= ~self.masks[ids[refidx]][0,item['source_index']] & ~self.masks[ids[j]][0,ti]
            uv=raw[keep,3:5].long().cuda();rk=len(uv)/(h*w);rf=torch.unique(uv[:,1]*w+uv[:,0]).numel()/(h*w)
            iskey=min(rk,rf)<self.threshold
            decisions.append(dict(frame=ids[j],reference=ids[refidx],is_keyframe=iskey,source_fraction=rk,target_fraction=rf,local_index=j,reference_index=refidx))
            if iskey:refidx=j
        return decisions
