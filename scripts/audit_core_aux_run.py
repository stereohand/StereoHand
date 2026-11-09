"""Validate saved core/auxiliary graph, retrieval history and pose exports."""
import argparse
import json
from pathlib import Path
import numpy as np


def audit(root):
    read=lambda name:json.loads((root/name).read_text())
    result=read('SUCCESS.json');protocol=read('protocol.json');config=protocol['config']
    assert result['complete'] and result['frames']==150
    assert config['keyframe_topology']=='core_aux' and config['keyframe_persistence']=='all'
    assert config['global_ba_policy']=='window' and config['loop'] is False
    assert config['keyframe_threshold']==.333
    windows=[json.loads(s) for s in (root/'windows.jsonl').read_text().splitlines()]
    retrieval=[json.loads(s) for s in (root/'core_retrieval.jsonl').read_text().splitlines()]
    globals_=[json.loads(s) for s in (root/'global.jsonl').read_text().splitlines()]
    cores={0};aux=set();keys={0};current=0;expected_history=[0];chain=set();previous=0
    retrieval_candidates={};ri=0
    for row in windows:
        assert row['history']==expected_history
        assert set(row['history'])<=cores
        assert len(row['history'])<=config['n_his']
        assert len(set(row['inference_frame_indices']))==len(row['inference_frame_indices'])
        assert len(row['inference_frame_indices'])<=config['n_his']+config['n_new']
        selected=sorted(row['selected_keyframes'])
        assert set(row['promoted_keyframes'])==set(selected)
        for fid in selected:chain.add((previous,fid));previous=fid
        if selected:
            current=selected[-1]
            assert row['core_keyframe']==current
            query=retrieval[ri];ri+=1
            assert query['query']==current
            candidates=query['candidates'];neighbors=[x['frame'] for x in candidates]
            assert len(neighbors)==min(config['n_his']-1,len(cores))
            assert len(set(neighbors))==len(neighbors) and set(neighbors)<=cores
            scores=[x['similarity'] for x in candidates]
            assert scores==sorted(scores,reverse=True)
            retrieval_candidates[current]=set(neighbors)
            expected_history=[current]+neighbors
            cores.add(current);aux.update(selected[:-1]);keys.update(selected)
        else:
            assert row['core_keyframe'] is None
        assert row['next_history']==expected_history
        assert set(row['auxiliary_keyframes'])==set(selected[:-1])
    assert ri==len(retrieval)==len(globals_)==len(cores)-1==result['global_calls']
    assert cores==set(read('core_keyframes.json'))
    assert aux==set(read('auxiliary_keyframes.json'))
    assert keys==set(read('keyframes.json'))==cores|aux
    for edge in read('graph_edges.json'):
        a,b=edge['source'],edge['target']
        assert a in keys and b in keys
        if a==b:
            assert edge['source_eye']!=edge['target_eye']
        elif edge['kind']=='temporal':
            assert tuple(sorted((a,b))) in chain
        else:
            assert edge['kind']=='core_retrieval' and a in cores and b in cores
            assert min(a,b) in retrieval_candidates[max(a,b)]
    poses=read('poses.json')
    trajectory=np.load(root/'trajectory.npz')['camera_to_world']
    assert np.isfinite(trajectory).all()
    for fid,row in poses.items():
        fid=int(fid)
        if row['keyframe']:
            assert fid in keys
            expected=np.asarray(row['T_world'])
        else:
            assert fid not in keys
            parent=row['reference_keyframe']
            assert parent==max(k for k in keys if k<fid)
            expected=np.asarray(poses[str(parent)]['T_world'])@row['T_relative']
        np.testing.assert_allclose(trajectory[fid],expected,atol=1e-7)
    schedule=(read('SEARCH_SCHEDULE.json') if (root/'SEARCH_SCHEDULE.json').exists() else
              dict(radius=result['matching_radius'],dilation_max=result['matching_dilation'],
                   kernel_calls=result['matching_search_calls']))
    assert schedule['radius'] in (2,3,4) and schedule['dilation_max']==1
    assert schedule['kernel_calls']>0
    assert read('VALIDATION.json')['world_hand_export_consistent']
    return dict(passed=True,frames=result['frames'],windows=len(windows),
                core_count=len(cores),auxiliary_count=len(aux),global_calls=len(globals_),
                radius=schedule['radius'],dilation=1,n_his=config['n_his'],n_new=config['n_new'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report=audit(args.output)
    (args.output/'TOPOLOGY_AUDIT.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
