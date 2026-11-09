import unittest
import numpy as np
from stereohand.slam.factor_cache import required_pairs,promoted_keyframes,temporal_edges
from stereohand.slam.pose_store import PoseStore

class WindowKeyframes(unittest.TestCase):
    def test_promotion_and_global_edges(self):
        ids=[20,10,0,21,22,23,24,25,26];selected={21,23,25,26}
        self.assertEqual(promoted_keyframes(selected,'window_last'),{26})
        self.assertEqual(promoted_keyframes(set(),'window_last'),set())
        local=required_pairs(ids,3,selected,False)
        pairs=required_pairs(ids,3,selected,True,'window_last')
        expected=set(local)
        global_indices=[0,1,2,8]
        for i in global_indices:
            expected.update(((2*i,2*i+1),(2*i+1,2*i)))
            for j in global_indices:
                if i<j:expected.update(temporal_edges(i,j))
        self.assertEqual(pairs,expected)
        for i in (1,2):
            for j in (3,5,7):self.assertFalse(set(temporal_edges(i,j))&pairs)
        self.assertTrue(local<=pairs)
    def test_promoted_only_history(self):
        from stereohand.slam.history_graph import select_history
        keys={0}
        for selected in ({1,2,3},{4,6,7},{8,9,12}):keys.update(promoted_keyframes(selected,'window_last'))
        self.assertEqual(select_history(sorted(keys),3,13),[12,7,3])
    def test_window_only_pose_follows_global_anchor(self):
        s=PoseStore();s.add_root(0)
        t=np.eye(4);t[0,3]=1
        s.add(1,0,t,False);s.add(2,0,t,True)
        changed=np.eye(4);changed[1,3]=2;s.update_keyframe(0,changed)
        np.testing.assert_allclose(s.world(1),changed@t)
        self.assertFalse(s.frames[1]['keyframe'])
