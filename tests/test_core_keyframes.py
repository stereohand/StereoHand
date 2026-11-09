"""Core retrieval, graph sparsity, and global-update propagation contracts."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import ExitStack, redirect_stdout
import io

import numpy as np
import torch

from stereohand.slam.core_keyframes import CoreDatabase, CoreRetrieval, core_temporal_pairs
from stereohand.slam.factor_cache import required_pairs, temporal_edges


class CoreDatabaseTests(unittest.TestCase):
    def test_cosine_history_not_recency_and_no_recent_exclusion(self):
        db = CoreDatabase(3)
        self.assertEqual(db.update(0, [1, 0]), [])
        self.assertEqual(db.history(), [0])
        self.assertEqual(db.update(3, [0, 1])[0]['frame'], 0)
        self.assertEqual(db.history(), [3, 0])
        db.update(6, [10, 1])
        self.assertEqual(db.history(), [6, 0, 3])
        db.update(9, [0, 1])
        self.assertEqual(db.history(), [9, 3, 6])
        self.assertEqual(len(set(db.history())), 3)

    def test_deterministic_ties_and_single_history(self):
        db = CoreDatabase(3)
        for fid in (0, 3, 6, 9):db.update(fid, [1, 1])
        self.assertEqual(db.history(), [9, 0, 3])
        db = CoreDatabase(1)
        for fid in (0, 3, 6):self.assertEqual(db.update(fid, [1, 0]), [])
        self.assertEqual(db.history(), [6])

    def test_invalid_updates_do_not_mutate_database(self):
        db = CoreDatabase(3);db.update(0, [1, 0])
        for fid, vector in ((0, [1, 0]), (1, [np.nan, 1]), (1, [0, 0]), (1, [1, 0, 0])):
            with self.assertRaises(ValueError):db.update(fid, vector)
            self.assertEqual(db.history(), [0])

    def test_sparse_graph_and_unchanged_local_constraints(self):
        ids=[20, 0, 10, 21, 22, 23, 24, 25];selected={21,23,25}
        actual=core_temporal_pairs(ids,3,selected)
        chain=[0,3,5,7]
        expected={(2*i+e,2*i+1-e) for i in chain for e in (0,1)}
        for i,j in zip(chain[:-1],chain[1:]):expected.update(temporal_edges(i,j))
        self.assertEqual(actual,expected)
        local=required_pairs(ids,3,selected,False)
        self.assertEqual(required_pairs(ids,3,selected,True,topology='core_aux'),local|expected)
        self.assertFalse(set(temporal_edges(3,7))&actual)
        self.assertFalse(set(temporal_edges(1,3))&actual)
        with self.assertRaises(ValueError):
            required_pairs(ids,3,selected,True,persistence='window_last',topology='core_aux')


class ReconstructionPolicyTests(unittest.TestCase):
    """Run the actual reconstruction controller, graph and pose store on CPU.

    Neural inference, measurement generation and numerical solves are injected
    fixtures. These tests validate scheduling/export, not learned accuracy.
    The existing geometry tests exercise real PnP separately.
    """
    def run_fixture(self, reject_retrieval=False, eager=False):
        from stereohand import reconstruction as runner
        from stereohand.slam.settings import BASE, gate_key
        h,w=4,8;area=h*w
        yy,xx=torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
        uv=torch.stack((xx,yy),-1).reshape(-1,2).float()
        points=torch.cat((uv*.01,torch.ones(area,1)*2),-1).reshape(h,w,3)
        selected={1,3,4,6,7,9}
        frames=13
        seen=[];exports=[]
        class Sequence:
            provenance={'fixture':True}
            timestamps=np.arange(frames,dtype=float)*.1
            source_ids=np.arange(frames)
            def __len__(self):return frames
            def batch(self,ids):
                images=torch.tensor(ids).reshape(1,-1,1,1,1).expand(1,-1,3,h,w).float()
                return dict(images=images,source_frame_ids=torch.tensor([ids]),
                            right_support=torch.ones(1,len(ids),1,h,w))
        class Hands:
            def __init__(self):self.frames={}
            def add(self,ids,pred):
                for i in ids:self.frames.setdefault(i,{'valid':np.array([True,True])})
            def export(self,out,poses,*args):exports.append(poses.copy())
        class Model:
            mano=SimpleNamespace(mano_right=SimpleNamespace(faces=np.empty((0,3))),
                                 mano_left=SimpleNamespace(faces=np.empty((0,3))))
            def infer(self,data,include_mano=True,**kw):
                ids=data['source_frame_ids'][0].tolist()
                seen.append((include_mano,ids))
                return dict(image_hw=(h,w),ids=ids,provenance={'observed_decode_calls':1})
            def tracking_acceleration_stats(self):return {}
        def make_item(st):
            return dict(source=st[0],target=st[1],
                        data=torch.cat((points.reshape(-1,3),uv,torch.ones(area,1)*np.log(2),torch.ones(area,1)),-1),
                        source_index=torch.arange(area),flags=torch.full((area,),255,dtype=torch.uint8),
                        stereo_gates={gate_key(dict(BASE,hand=False)):torch.ones(area,dtype=torch.bool)})
        def fixtures(ids,canonical,selector):
            for fid in ids:
                canonical.setdefault(fid,(points.repeat(2,1,1,1).clone(),torch.ones(2,h,w,dtype=torch.bool)))
                selector.masks[fid]=torch.zeros(2,area,dtype=torch.bool)
        def decisions(ids,nh):
            ref=0;rows=[]
            for j in range(nh,len(ids)):
                rows.append(dict(frame=ids[j],is_keyframe=ids[j] in selected,local_index=j,reference_index=ref))
                if ids[j] in selected:ref=j
            return rows
        def packing(stub,pairs):
            ids=stub['frame_indices'];T=torch.eye(4).repeat(len(ids),1,1)
            T[:,0,3]=torch.tensor(ids)*.01-ids[0]*.01
            return dict(factors=[make_item(st) for st in pairs],K=torch.eye(3).repeat(2*len(ids),1,1),
                        E=torch.eye(4).repeat(2*len(ids),1,1),pred_poses=T)
        def tracking(stub,pred,C,support,canonical,selector,data,spec,nh,global_enabled,**kw):
            ids=stub['frame_indices'];fixtures(ids,canonical,selector)
            rows=decisions(ids,nh)
            wanted=required_pairs(ids,nh,{x['frame'] for x in rows if x['is_keyframe']},global_enabled,
                                  persistence=kw['persistence'],topology=kw['topology'])
            pairs=[(x['source'],x['target']) for x in stub['factors'] if (x['source'],x['target']) in wanted]
            return packing(stub,pairs),rows,dict(candidate_directed_factors=len(stub['factors']),
                                                built_directed_factors=len(pairs),search_calls=2*len(pairs))
        selector=SimpleNamespace(masks={})
        selector.decide=lambda ids,pred,data,batch,spec,nh,canonical:decisions(ids,nh)
        def all_factors(stub,pred,C,support,canonical,**kw):
            fixtures(stub['frame_indices'],canonical,selector)
            return packing(stub,[(x['source'],x['target']) for x in stub['factors']])
        def local_solve(T,S,*args,**kw):
            return T,S,dict(accepted=True,converged=True,invalid_projections=0,anchors=[0])
        def global_solve(T,S,*args,**kw):
            out=T.clone();out[1:,1,3]+=.1
            return out,S,dict(accepted=True,converged=True,invalid_projections=0,cost_before=2.,cost_after=1.)
        def describe(self,rgb):
            fid=int(rgb[0,0,0]);return {0:[1,0],3:[0,1],6:[1,.1],9:[0,1]}[fid]
        def verify(f,*args):return ([],{'accepted':False}) if reject_retrieval else (f,{'accepted':True})
        # Redirect CUDA allocation only for this controller fixture; production
        # code continues to use the explicit CUDA backend and real models.
        with tempfile.TemporaryDirectory() as temp,ExitStack() as stack:
            checkpoint=Path(temp)/'salad.pt';checkpoint.touch()
            cfg=dict(model={'dinov2_repo':temp},n_his=3,n_new=3,loop=False,keyframe_topology='core_aux',
                     global_ba_policy='window',keyframe_persistence='all',matching_backend='torch',
                     ba_backend='torch',local_ba_backend='torch',hand_refinement=False,
                     salad_checkpoint=str(checkpoint),matching_build='eager' if eager else 'lazy')
            out=Path(temp)/'output'
            for name in ('ones','zeros','tensor','as_tensor'):
                original=getattr(torch,name)
                def alloc(*args,_original=original,**kw):
                    if kw.get('device')=='cuda':kw['device']='cpu'
                    return _original(*args,**kw)
                stack.enter_context(patch.object(torch,name,side_effect=alloc))
            stack.enter_context(patch.object(torch.Tensor,'cuda',lambda self,*a,**kw:self))
            for name in ('synchronize','reset_peak_memory_stats','max_memory_allocated'):
                stack.enter_context(patch.object(torch.cuda,name,return_value=0))
            stack.enter_context(patch.object(runner,'HandResults',Hands))
            stack.enter_context(patch.object(runner,'build_tracking_factors',tracking))
            stack.enter_context(patch.object(runner,'build_factors',all_factors))
            stack.enter_context(patch('stereohand.slam.factors.build_factors',all_factors))
            stack.enter_context(patch('stereohand.slam.history_keyframes.OnlineKeyframes',return_value=selector))
            stack.enter_context(patch.object(runner,'solve',local_solve))
            stack.enter_context(patch('stereohand.slam.history_graph.solve',global_solve))
            graph_type=runner.KeyframeGraph
            stack.enter_context(patch.object(runner,'KeyframeGraph',lambda **kw:graph_type(device='cpu',**kw)))
            stack.enter_context(patch('stereohand.slam.salad_inference.load_salad',return_value=None))
            stack.enter_context(patch.object(CoreRetrieval,'describe',describe))
            stack.enter_context(patch('stereohand.slam.loop.verify_pair',verify))
            stack.enter_context(redirect_stdout(io.StringIO()))
            result=runner.reconstruct(Sequence(),cfg,out,model=Model())
            saved={name:json.loads((out/name).read_text()) for name in
                   ('poses.json','core_keyframes.json','auxiliary_keyframes.json','graph_edges.json','SUCCESS.json')}
            windows=[json.loads(row) for row in (out/'windows.jsonl').read_text().splitlines()]
        self.assertTrue(saved['SUCCESS.json']['complete'])
        self.assertEqual(saved['core_keyframes.json'],[0,3,6,9])
        self.assertEqual(saved['auxiliary_keyframes.json'],[1,4,7])
        self.assertEqual([r['history'] for r in windows],[[0],[3,0],[6,0,3],[9,3,6]])
        self.assertEqual(windows[-1]['core_keyframe'],None)
        self.assertEqual(windows[-1]['next_history'],[9,3,6])
        self.assertEqual(result['global_calls'],3)
        self.assertEqual(result['global_applied'],3)
        pairs=lambda kind:{tuple(sorted((x['source'],x['target']))) for x in saved['graph_edges.json']
                           if x['kind']==kind and x['source']!=x['target']}
        self.assertEqual(pairs('temporal'),{(0,1),(1,3),(3,4),(4,6),(6,7),(7,9)})
        retrieved=pairs('core_retrieval')
        self.assertEqual(retrieved,set() if reject_retrieval else {(0,3),(0,6),(3,6),(3,9),(6,9)})
        records=saved['poses.json']
        for fid,anchor in ((2,1),(5,4),(8,7),(10,9),(11,9),(12,9)):
            row=records[str(fid)]
            self.assertFalse(row['keyframe'])
            self.assertEqual(row['reference_keyframe'],anchor)
            np.testing.assert_allclose(exports[0][fid],np.asarray(records[str(anchor)]['T_world'])@row['T_relative'])
        self.assertEqual([ids for tracking,ids in seen if tracking],
                         [[0,1,2,3],[3,0,4,5,6],[6,0,3,7,8,9],[9,3,6,10,11,12]])
        self.assertEqual([ids for tracking,ids in seen if not tracking],[[3,0],[6,0,3],[9,3,6]])
        self.assertGreater(exports[0][2,1,3],0.)

    def test_lazy_controller_and_export(self):self.run_fixture()
    def test_eager_controller_has_same_sparse_graph(self):self.run_fixture(eager=True)
    def test_retrieval_rejection_preserves_history_and_temporal_chain(self):self.run_fixture(reject_retrieval=True)


class NumericalGraphTests(unittest.TestCase):
    def test_real_ba_refines_core_and_auxiliary_and_moves_bound_frames(self):
        from stereohand.slam.history_graph import KeyframeGraph
        from stereohand.slam.pose_store import PoseStore
        from stereohand.slam.dense_rig import Factor
        ids=[0,1,3,4,6];rng=np.random.default_rng(18)
        world=np.column_stack((rng.uniform(-.3,.9,80),rng.uniform(-.3,.3,80),rng.uniform(2,4,80)))
        truth={i:np.eye(4) for i in ids}
        for i in ids:truth[i][0,3]=i*.1
        initial={i:T.copy() for i,T in truth.items()}
        for i in ids[1:]:initial[i][:3,3]+=[.03*np.sin(i),.04,.02]
        store=PoseStore();store.add_root(0)
        for a,b in zip(ids[:-1],ids[1:]):store.add(b,a,np.linalg.inv(initial[a])@initial[b],True)
        relative=np.eye(4);relative[0,3]=.1;store.add(2,1,relative)
        old_frame=store.world(2).copy()
        K=np.array([[80,0,32],[0,80,24],[0,0,1]],np.float32)
        E=np.tile(np.eye(4,dtype=np.float32),(2,1,1));E[1,0,3]=-.12
        graph=KeyframeGraph(device='cpu',max_iters=20,backend='torch')
        for fid in ids:
            graph.add_node(fid,torch.from_numpy(K).repeat(2,1,1),torch.from_numpy(E),torch.zeros(2))
        pairs=set()
        for j in range(len(ids)):pairs.update(((2*j,2*j+1),(2*j+1,2*j)))
        for i,j in ((0,1),(1,2),(2,3),(3,4),(0,2),(0,4),(2,4)):
            pairs.update(temporal_edges(i,j))
        factors=[]
        for s,t in sorted(pairs):
            source=(world-truth[ids[s//2]][:3,3])+E[s%2,:3,3]
            target=(world-truth[ids[t//2]][:3,3])+E[t%2,:3,3]
            pixel=target@K.T;uv=pixel[:,:2]/pixel[:,2:]
            data=np.column_stack((source,uv,np.log(target[:,2]),np.ones(len(world)))).astype(np.float32)
            factors.append(Factor(s,t,torch.from_numpy(data)))
        graph.add_edges(ids,factors,set(ids))
        before=sum(np.linalg.norm(store.world(i)[:3,3]-truth[i][:3,3]) for i in ids)
        receipt=graph.optimize(store)
        after=sum(np.linalg.norm(store.world(i)[:3,3]-truth[i][:3,3]) for i in ids)
        self.assertTrue(receipt['applied'],receipt)
        self.assertLess(after,before*.2)
        self.assertLess(receipt['cost_after'],receipt['cost_before'])
        np.testing.assert_allclose(store.world(0),np.eye(4))
        np.testing.assert_allclose(store.world(2),store.world(1)@relative)
        self.assertGreater(np.linalg.norm(store.world(2)-old_frame),.01)


if __name__=='__main__':unittest.main()
