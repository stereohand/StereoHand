import unittest
import torch


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
class InferenceTests(unittest.TestCase):
    @torch.no_grad()
    def test_rope_actual_upstream(self):
        import os
        import sys
        if os.environ.get('STEREOHAND_PI3_REPO'):
            sys.path.insert(0, os.environ['STEREOHAND_PI3_REPO'])
        try:
            from pi3.models.layers.pos_embed import RoPE2D
        except ImportError:
            self.skipTest('Install Pi3 or set STEREOHAND_PI3_REPO')
        from stereohand.slam.cuda_inference import RopeForward
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            m=RoPE2D();f=RopeForward(m);f.capacity=38
            for b,h,t,d in ((2,4,17,64),(4,16,1004,64),(1,16,16064,64)):
                x=torch.randn((b,t,h,3*d),device='cuda',dtype=dtype)[...,::3].permute(0,2,1,3)
                pos=torch.randint(0,38,(b,t,2),device='cuda')
                pos[:,0]=0;pos[:,-1]=37
                expected=m(x,pos);actual=f(x,pos)
                self.assertTrue(torch.equal(expected,actual),(dtype,b,t,float((expected-actual).abs().max())))

    @torch.no_grad()
    def test_graph_replay_inputs_and_output_ownership(self):
        from stereohand.slam.cuda_inference import GraphForward
        f=GraphForward(lambda a,b: (a*b+1,{'sum':a+b}),max_buckets=2)
        a=torch.randn(4,5,device='cuda');b=torch.randn_like(a)
        output=f(a,b);saved=output[0].clone()
        a.mul_(2);b.add_(3)
        updated=f(a,b)
        self.assertTrue(torch.equal(updated[0],a*b+1))
        self.assertTrue(torch.equal(updated[1]['sum'],a+b))
        self.assertTrue(torch.equal(output[0],saved))
        f(a[:1],b[:1]);f(a[:2],b[:2])
        self.assertEqual(len(f.buckets),2);self.assertEqual(f.fallbacks,1)

    def test_instance_overrides_restore_exact_attribute_state(self):
        from stereohand.slam.cuda_inference import InferenceAcceleration
        class Target:
            def method(self):return 'original'
        obj=Target();obj.owned=17
        adapter=object.__new__(InferenceAcceleration);adapter.restores=[];adapter.graphs={};adapter.ropes=[]
        adapter.replace(obj,'method',lambda:'temporary');adapter.replace(obj,'owned',31)
        self.assertEqual(obj.method(),'temporary')
        adapter.close()
        self.assertNotIn('method',obj.__dict__);self.assertEqual(obj.method(),'original')
        self.assertEqual(obj.owned,17)



if __name__=='__main__':unittest.main()
