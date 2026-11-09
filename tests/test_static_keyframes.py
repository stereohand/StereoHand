import unittest
import torch
from stereohand.slam.history_keyframes import OnlineKeyframes
from stereohand.slam.settings import BASE,gate_key

class StaticCoverage(unittest.TestCase):
    def run_case(self, policy='valid_static', backend='torch', device='cpu', invalid=(), dynamic=(), source_dynamic=(), duplicate=False):
        spec=dict(BASE,hand=False)
        selector=OnlineKeyframes(dict(keyframe_denominator=policy,keyframe_coverage_backend=backend),.333)
        desc=torch.ones(2,2,1,4,1,device=device)
        for i in dynamic:desc[1,:,:,i]=-1
        pts=torch.ones(2,2,1,4,3,device=device)
        valid=torch.ones(2,2,1,4,dtype=torch.bool,device=device)
        for frame,i in invalid:valid[frame,:,:,i]=False
        pred=dict(image_hw=(1,4),desc=desc,points_gt_k=pts,points_gt_k_valid=valid,
                  camera_poses=torch.eye(4,device=device).repeat(2,2,1,1),K=torch.eye(3,device=device).repeat(2,2,1,1))
        def project(*args):return torch.arange(4,device=device)[None],torch.ones(1,4,dtype=torch.bool,device=device)
        selector.project=project
        selector.masks[0]=torch.zeros(2,4,dtype=torch.bool,device=device)
        selector.masks[0][:,list(source_dynamic)]=True
        raw=torch.zeros(4,7,device=device);raw[:,3]=torch.arange(4,device=device)
        if duplicate:raw[:,3]=0
        item=dict(source=0,target=2,data=raw,source_index=torch.arange(4,device=device),
                  flags=torch.full((4,),255,dtype=torch.uint8,device=device),stereo_gates={gate_key(spec):torch.ones(4,dtype=torch.bool,device=device)})
        data=dict(right_support=torch.ones(1,2,1,1,4,dtype=torch.bool,device=device))
        return selector.decide([0,1],pred,data,dict(factors=[item]),spec,canonical={i:(pts[i],valid[i]) for i in range(2)})[0]
    def test_all_static(self):
        for policy in ('full_image','valid_static'):
            x=self.run_case(policy);self.assertEqual((x['source_fraction'],x['target_fraction']),(1.,1.))
    def test_separate_domains(self):
        x=self.run_case(invalid=((0,0),),dynamic=(1,),source_dynamic=(2,))
        self.assertEqual((x['source_pixels'],x['target_pixels']),(2,3))
        self.assertEqual((x['source_count'],x['target_count']),(1,1))
        self.assertAlmostEqual(x['source_fraction'],.5);self.assertAlmostEqual(x['target_fraction'],1/3)
    def test_static_area_invariance(self):
        x=self.run_case(dynamic=(1,2),source_dynamic=(1,2))
        self.assertEqual((x['source_fraction'],x['target_fraction']),(1.,1.))
    def test_duplicate_targets(self):
        x=self.run_case(duplicate=True);self.assertEqual((x['source_count'],x['target_count']),(4,1))
    def test_empty(self):
        x=self.run_case(invalid=tuple((0,i) for i in range(4)))
        self.assertTrue(x['empty_static_domain']);self.assertTrue(x['is_keyframe']);self.assertEqual(x['source_fraction'],0)
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_equivalence(self):
        for kw in ({},{'duplicate':True},{'invalid':((0,0),),'dynamic':(1,),'source_dynamic':(2,)},{'invalid':tuple((0,i) for i in range(4))}):
            a=self.run_case(device='cuda',**kw);b=self.run_case(device='cuda',backend='cuda',**kw)
            self.assertEqual(a,b)
