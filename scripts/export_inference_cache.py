"""Build a version-bound local inference cache and a ready-to-run JSON config."""
import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from stereohand.cli import load_config
    from stereohand.slam.shared_heads import SharedHeads
    from stereohand.slam.startup_cache import export
    from stereohand.slam.startup_storage import pack_storage
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True, help='New cache directory')
    a = p.parse_args()
    c = load_config(a.config)
    c['model'].pop('inference_cache', None)
    torch.set_num_threads(4)
    torch.manual_seed(123)
    # Runtime adapters own private forward closures/CUDA graphs. Serialize the
    # original frozen modules; configure adapters after restoring the snapshot.
    model = SharedHeads(dict(c['model'], tracking_acceleration={}), device='cpu')
    packing = pack_storage(model)
    manifest = export(model, c['model'], a.output)
    (Path(a.output)/'PACKING.json').write_text(json.dumps(packing, indent=2))
    c['model']['inference_cache'] = str(Path(a.output).resolve())
    (Path(a.output)/'reconstruct.json').write_text(json.dumps(c, indent=2))
    print(json.dumps({'complete': True, 'cache': str(Path(a.output).resolve()),
                      'reference_startup': manifest['reference_startup'],
                      'export_seconds': manifest['export_seconds'],
                      'bytes': manifest['module_bytes']}), flush=True)


if __name__ == '__main__':
    main()
