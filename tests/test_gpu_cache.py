import unittest
import torch
from stereohand.slam.dense_rig import Factor
from stereohand.slam.history_graph import KeyframeGraph
from stereohand.hand_results import MotionScores


@unittest.skipUnless(torch.cuda.is_available(),'CUDA GPU required')
class GPUCacheTests(unittest.TestCase):
    def test_incremental_edges_and_rollback_accounting(self):
        graph=KeyframeGraph(gpu_cache_gib=.01)
        for fid in (0,1):graph.add_node(fid,torch.eye(3).repeat(2,1,1),torch.eye(4).repeat(2,1,1),torch.zeros(2))
        data=torch.ones(64,7,device='cuda');f=Factor(0,2,data)
        keys=graph.add_edges([0,1],[f],{0,1});cached=graph.edges[keys[0]][0]
        self.assertTrue(cached.is_cuda);self.assertTrue(graph.nodes[0][0].is_cuda)
        self.assertEqual(graph.add_edges([0,1],[f],{0,1}),[])
        self.assertEqual(cached.data_ptr(),graph.edges[keys[0]][0].data_ptr())
        self.assertEqual(graph.cache_bytes,data.numel()*data.element_size())
        graph.remove_edges(keys);self.assertEqual(graph.cache_bytes,0);self.assertFalse(graph.edges)
    def test_zero_budget_keeps_cpu_storage(self):
        graph=KeyframeGraph(gpu_cache_gib=0)
        for fid in (0,1):graph.add_node(fid,torch.eye(3).repeat(2,1,1),torch.eye(4).repeat(2,1,1),torch.zeros(2))
        keys=graph.add_edges([0,1],[Factor(0,2,torch.ones(64,7,device='cuda'))],{0,1})
        self.assertFalse(graph.edges[keys[0]][0].is_cuda);self.assertEqual(graph.cache_bytes,0)
    def test_motion_scores_keep_index_device(self):
        mask=torch.tensor([[True,False,False],[False,True,False]],device='cuda')
        scores=MotionScores({4:mask});idx=torch.tensor([1,2],device='cuda')
        torch.testing.assert_close(scores[4,0,idx],torch.ones(2,device='cuda'))
        frozen=torch.arange(30).reshape(5,2,3).float();scores=MotionScores({},frozen)
        torch.testing.assert_close(scores[4,0,idx],frozen[4,0,[1,2]].cuda())
        torch.testing.assert_close(scores[4,0,idx.cpu()],frozen[4,0,[1,2]])
