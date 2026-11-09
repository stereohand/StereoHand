"""Reconstruction-specific radius overrides must not leak between runs."""
import unittest
from unittest.mock import patch
import torch
from stereohand.slam import factor_search


class ScheduleTests(unittest.TestCase):
    def test_nested_schedule_restores_after_failure_and_scopes_reference_backend(self):
        x = torch.empty(0)
        seen = []
        def ref(source, target, uv, pred, radius, backend):
            seen.append(radius)
            return None
        with patch.object(factor_search, 'reference_search', ref):
            factor_search.search(x,x,x,x,12,backend='torch')
            with factor_search.schedule(3,1):
                factor_search.search(x,x,x,x,12,backend='torch')
                try:
                    with factor_search.schedule(2,1):
                        factor_search.search(x,x,x,x,12,backend='torch')
                        raise RuntimeError('test unwind')
                except RuntimeError:
                    pass
                factor_search.search(x,x,x,x,12,backend='torch')
            factor_search.search(x,x,x,x,12,backend='torch')
        self.assertEqual(seen,[12,3,2,3,12])

    def test_bad_schedule_is_rejected_before_reconstruction(self):
        for radius,dilation in [(3.0,1),(True,1),(3,2),(4,0),(-1,1)]:
            with self.assertRaises(ValueError):
                with factor_search.schedule(radius,dilation):
                    self.fail('invalid schedule entered')

    def test_runtime_dispatch_reaches_selected_cuda_kernel_schedule(self):
        from pathlib import Path
        import json,tempfile
        from stereohand import reconstruction
        with patch.object(reconstruction, '_reconstruct', return_value='sentinel') as run:
            def inspect(*a,**kw):
                self.assertEqual(factor_search._schedule.get(),(3,1))
                return 'sentinel'
            run.side_effect=inspect
            self.assertEqual(reconstruction.reconstruct(None,{'matching_radius':3,'matching_dilation':1},'unused'),'sentinel')
        self.assertIsNone(factor_search._schedule.get())
