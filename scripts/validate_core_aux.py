"""CPU policy/geometry regression; does not load checkpoints or run CUDA."""
import argparse
import json
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    # Some inherited tests replace sys.modules temporarily. Initialize the
    # comparison helper's lazy distributed imports before those contexts.
    torch.testing.assert_close(torch.zeros(1), torch.zeros(1))
    names = ['test_core_keyframes', 'test_loop', 'test_factor_cache',
             'test_window_keyframes', 'test_exports', 'test_static_keyframes']
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = dict(success=result.wasSuccessful(), tests_run=result.testsRun,
                  failures=len(result.failures), errors=len(result.errors),
                  skipped=[{'test': str(test), 'reason': reason} for test, reason in result.skipped],
                  torch_version=torch.__version__, cuda_available=torch.cuda.is_available(),
                  scope='CPU retrieval/topology/controller, actual PnP and numerical BA, final-pose export',
                  neural_inference_evaluated=False, real_scene_pose_accuracy_evaluated=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2))
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
