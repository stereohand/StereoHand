import tempfile
import unittest
from pathlib import Path
import numpy as np
from stereohand.hand_results import HandResults, hand_presence, transform_points
from stereohand.sequence import validate_calibration

class ExportTests(unittest.TestCase):
    def test_empty_mask_suppresses_fallback_crop(self):
        masks=np.zeros((2,2,4,4));masks[0,1,2,2]=1
        valid=hand_presence(np.ones((2,2),bool),masks)
        np.testing.assert_array_equal(valid,[[False,True],[False,False]])
    def test_final_pose_updates_all_historical_hands(self):
        hands=HandResults();n=2
        for f in range(n):hands.frames[f]=dict(joints=np.zeros((2,21,3)),vertices=np.zeros((2,778,3)),valid=np.ones(2,bool),global_orient_camera=np.tile(np.eye(3),(2,1,1,1)),hand_pose=np.tile(np.eye(3),(2,15,1,1)),betas=np.zeros((2,10)))
        poses=np.tile(np.eye(4),(n,1,1));poses[0,0,3]=3;poses[1,1,3]=4
        with tempfile.TemporaryDirectory() as temp:
            hands.export(Path(temp),poses,np.arange(n),np.arange(n)*.1,np.zeros((2,1,3),int))
            camera=np.load(Path(temp)/'hands_camera.npz');world=np.load(Path(temp)/'hands_world.npz')
            np.testing.assert_array_equal(camera['joints'],0)
            np.testing.assert_allclose(world['joints'][0,:,0],[[3,0,0],[3,0,0]])
            np.testing.assert_allclose(world['joints'][1,:,0],[[0,4,0],[0,4,0]])
            np.testing.assert_array_equal(world['camera_to_world'],poses)
    def test_nonmetric_stereo_is_rejected(self):
        K=np.diag([400,400,1]);T=np.eye(4)
        with self.assertRaises(ValueError):validate_calibration(K,T)
        T[0,3]=-.12;validate_calibration(K,T)
        T[0,0]=-1
        with self.assertRaises(ValueError):validate_calibration(K,T)

if __name__=='__main__':unittest.main()
