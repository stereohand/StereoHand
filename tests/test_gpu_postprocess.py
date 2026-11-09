"""Numerical checks for the selected GPU postprocess subset."""
import unittest
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from stereohand.refinement.gpu import expmap, rotvec, fixed_betas, sg5_torch
from stereohand.refinement.postprocess import sg5_both
from stereohand.refinement.shape import estimate_fixed_betas


class PostprocessNumerics(unittest.TestCase):
    def check_device(self, device):
        rng = np.random.default_rng(17)
        vectors = rng.normal(size=(100,3))
        vectors[:5] = [[0,0,0],[1e-12,0,0],[np.pi,0,0],[0,-np.pi+1e-9,0],[0,0,1e-4]]
        matrices = Rotation.from_rotvec(vectors).as_matrix()
        actual = expmap(rotvec(torch.tensor(matrices,device=device))).cpu().numpy()
        np.testing.assert_allclose(actual,matrices,atol=2e-14,rtol=0)
        t = np.arange(19,dtype=float)*.1
        t[4:]+=.002; t[13:]+=1.
        valid = np.ones((19,2),bool); valid[[3,9],0]=False; valid[:15,1]=False
        xyz=rng.normal(size=(19,2,3))
        rotations=Rotation.from_rotvec(rng.normal(size=(19*2*16,3))*.08).as_matrix().reshape(19,2,16,3,3)
        reference=sg5_both(xyz,rotations,valid,t)
        candidate=sg5_torch(torch.tensor(xyz,device=device),torch.tensor(rotations,device=device),valid,t)
        for old,new in zip(reference,candidate):
            np.testing.assert_allclose(new.cpu().numpy(),old,atol=2e-12,rtol=0)
        beta=rng.normal(size=(19,2,10)).astype('float32'); beta[12,0]=100.
        expected,_,_,_=estimate_fixed_betas(beta,valid)
        actual,_=fixed_betas(torch.tensor(beta,device=device),valid)
        np.testing.assert_allclose(actual.cpu().numpy(),expected,atol=1e-7,rtol=0)
        self.assertTrue(np.array_equal(actual.cpu().numpy()[~valid],beta[~valid]))

    def test_cpu_numerics(self): self.check_device('cpu')

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_cuda_numerics(self): self.check_device('cuda')


if __name__=='__main__': unittest.main()
