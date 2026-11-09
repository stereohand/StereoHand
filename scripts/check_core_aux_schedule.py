"""GPU edge/tie fixtures for one scheduled radius before scene inference."""
import argparse
import json
from pathlib import Path
import torch
from validate_matching_schedule import fixtures

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--radius',type=int,choices=[2,3,4],required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rows=fixtures(((a.radius,1),))
    report=dict(passed=True,gpu=torch.cuda.get_device_name(),radius=a.radius,dilation=1,checks=rows)
    a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
