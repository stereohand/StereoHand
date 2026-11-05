"""CUDA/reference equations, non-rectified rig, anchors and recovery."""
import unittest
import torch
from stereohand.slam.dense_rig import Factor,linearize,robust_cost,solve,exp_se3
from stereohand.slam.cuda_ba import CudaNormalEquations


def scene(n=4,points=4097,device='cuda'):
    torch.manual_seed(713)
    T=torch.eye(4,device=device).repeat(n,1,1)
    for i in range(1,n):T[i]=exp_se3(torch.tensor([i*.1,.02*i,.01*i,.01*i,-.02*i,.005*i],device=device))
    E=torch.eye(4,device=device).repeat(n*2,1,1)
    E[1::2]=exp_se3(torch.tensor([-.12,.003,0,.002,.01,-.003],device=device))
    K=torch.tensor([[420.,0,259],[0,420.,189],[0,0,1]],device=device).repeat(n*2,1,1)
    scale=torch.linspace(-.07,.09,n*2,device=device)
    factors=[]
    pairs=[(2*i,2*i+1) for i in range(n)]+[(2*i+1,2*i) for i in range(n)]
    for i in range(n-1):pairs.extend([(2*i,2*i+2),(2*i+1,2*i+3),(2*i+2,2*i),(2*i+3,2*i+1)])
    for s,t in pairs:
        xyz=torch.rand(points,3,device=device);xyz[:,:2]=(xyz[:,:2]-.5)*2;xyz[:,2]=xyz[:,2]*3+1
        d=torch.cat((xyz/scale[s].exp(),torch.zeros(points,3,device=device),torch.rand(points,1,device=device)*.6+.4),1)
        f=Factor(s,t,d)
        r,_=linearize(T,scale,K,E,f,False)
        d[:,3:5]=r[:,:2];d[:,5]=r[:,2]*10  # includes subtraction of target log-scale
        factors.append(f)
    initial=T.clone();initial[1:,:3,3]+=.012
    return initial,scale+.025,K,E,factors,T


def reference_normal(T,S,K,E,factors,pi,si,dim,huber=True):
    H=torch.zeros(dim,dim,device=T.device,dtype=torch.float64);g=H.new_zeros(dim)
    for f in factors:
        r,J,_=linearize(T,S,K,E,f)
        mapping=T.new_zeros((14,dim))
        for side,fr in enumerate((f.source//2,f.target//2)):
            if fr in pi:
                for k in range(6):mapping[side*6+k,pi[fr]+k]=1
        for col,v in ((12,f.source),(13,f.target)):
            if v in si:mapping[col,si[v]]=1
        w=(f.data[:,6,None]*(torch.minimum(torch.ones_like(r),1.345/r.abs().clamp_min(1e-12)) if huber else 1)).sqrt()
        j=(J@mapping*w[:,:,None]).reshape(-1,dim).double();rr=(r*w).reshape(-1).double()
        H+=j.T@j;g+=j.T@rr
    return H,g


@unittest.skipUnless(torch.cuda.is_available(),'CUDA GPU required')
class CudaBATests(unittest.TestCase):
    def test_normal_and_cost(self):
        T,S,K,E,fs,_=scene();pi={i:(i-1)*6 for i in range(1,len(T))};si={i:len(pi)*6+i for i in range(len(S))};dim=len(pi)*6+len(S)
        normal=CudaNormalEquations(fs,pi,si,dim,T.device)
        for huber in (True,False):
            H,g=normal.normal(T,S,K,E,huber);Hr,gr=reference_normal(T,S,K,E,fs,pi,si,dim,huber)
            self.assertLess(float((H-Hr).norm()/Hr.norm()),2e-5)
            self.assertLess(float((g-gr).norm()/gr.norm()),2e-4)
            cost,bad=normal.cost(T,S,K,E,huber)
            ref=sum(float(robust_cost(linearize(T,S,K,E,f,False)[0],f.data[:,6],huber)) for f in fs)
            self.assertLess(abs(cost-ref)/ref,2e-5);self.assertEqual(bad,0)
    def test_recovery_and_fixed_anchor(self):
        T,S,K,E,fs,truth=scene(points=1001)
        a,sa,ra=solve(T,S,K,E,fs,max_iters=20,backend='torch')
        b,sb,rb=solve(T,S,K,E,fs,max_iters=20,backend='cuda')
        self.assertTrue(ra['accepted']);self.assertTrue(rb['accepted']);self.assertEqual(rb['invalid_projections'],0)
        torch.testing.assert_close(b[0],T[0],rtol=0,atol=0)
        self.assertLess(float((b-a).abs().max()),1e-3)
        self.assertLess(float((sb-sa).abs().max()),2e-3)
        self.assertLess(float((b[:, :3,3]-truth[:, :3,3]).abs().max()),2e-3)
    def test_local_fixed_poses_and_disconnected_anchors(self):
        T,S,K,E,fs,_=scene(points=129)
        f=[x for x in fs if x.source//2//2==x.target//2//2]
        b,s,rec=solve(T,S,K,E,f,max_iters=8,backend='cuda')
        self.assertEqual(rec['anchors'],[0,2]);torch.testing.assert_close(b[[0,2]],T[[0,2]],rtol=0,atol=0)
        b,s,rec=solve(T,S,K,E,fs,active_frames=[2,3],max_iters=8,backend='cuda')
        torch.testing.assert_close(b[:2],T[:2],rtol=0,atol=0)
    def test_invalid_projection_and_empty_factors(self):
        T,S,K,E,fs,_=scene(n=2,points=13)
        fs[0].data[0,2]=-1
        normal=CudaNormalEquations(fs,{1:0},{i:6+i for i in range(4)},10,T.device)
        _,bad=normal.cost(T,S,K,E,True)
        self.assertGreater(bad,0)
        _,_,r=solve(T,S,K,E,[],backend='cuda');self.assertFalse(r['accepted'])


if __name__=='__main__':unittest.main()
