"""Summarize measured static-domain threshold runs; no inference GT access."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root');a=p.parse_args();root=Path(a.root)
rows=[]
for run in sorted((root/'results').iterdir()):
    if not (run/'VALIDATION.json').exists() or not (run/'EXECUTION.json').exists():continue
    v=json.loads((run/'VALIDATION.json').read_text());e=json.loads((run/'EXECUTION.json').read_text())
    windows=[json.loads(x) for x in (run/'windows.jsonl').read_text().splitlines()]
    decisions=[d for w in windows for d in w['keyframe_decisions']]
    row=dict(name=run.name,keyframes=len(json.loads((run/'keyframes.json').read_text())),
        ate_cm=v['candidate']['rmse_cm'],p95_cm=v['candidate']['p95_cm'],**v['rpe_candidate'],
        compute_s=e['measured_compute_seconds'],**e['execution_seconds'],
        quality_gate=v['quality_gate'],pose_gate=(v['candidate']['rmse_cm']<=v['baseline']['rmse_cm']*1.02 and v['candidate']['p95_cm']<=v['baseline']['p95_cm']*1.05 and all(v['rpe_candidate'][k]<=v['rpe_baseline'][k]*1.05+.01 for k in v['rpe_candidate'])),empty_domains=sum(d.get('empty_static_domain',False) for d in decisions),
        decision_count=len(decisions),min_source_pixels=min(d.get('source_pixels',0) for d in decisions),
        min_target_pixels=min(d.get('target_pixels',0) for d in decisions))
    rows.append(row)
(root/'SWEEP.json').write_text(json.dumps(rows,indent=2))
for x in rows:print(x['name'],x['keyframes'],round(x['ate_cm'],4),round(x['translation_rmse_cm'],4),round(x['rotation_rmse_deg'],4),round(x['compute_s'],2),x['quality_gate'],x['empty_domains'])
