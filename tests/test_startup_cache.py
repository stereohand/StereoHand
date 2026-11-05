import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from stereohand.slam import startup_cache as cache


class StartupCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.weight = self.root/'source.pt'
        self.weight.write_bytes(b'reference')
        self.config = {'hand': {'wilor_root': str(self.root)}, 'backbones': {},
                       'mask_checkpoint': str(self.weight), 'mask_step': 7}
        self.model = SimpleNamespace(startup_timings={'backend': 'reference'},
                                     matching_token=torch.randn(2, 3), provenance={'token_policy': 'hand'})
        for name in cache.COMPONENTS:
            module = torch.nn.Linear(3, 2).eval()
            module.register_buffer('image_mean', torch.tensor([.1, .2, .3]), persistent=False)
            setattr(self.model, name, module)
        self.model.mano.mano_right = torch.nn.Linear(3, 2)
        self.model.mano.cfg = SimpleNamespace(wilor_root=str(self.root))
        self.path = self.root/'cache'
        with patch.object(cache, '_source_manifest', return_value={}):
            cache.export(self.model, self.config, self.path)
        self.config = dict(self.config, inference_cache=str(self.path))

    def test_exact_parameters_and_nonpersistent_buffers(self):
        restored = SimpleNamespace(startup_timings={})
        with patch.object(cache, '_prepare_imports'):
            cache.restore(restored, self.config, 'cpu')
        self.assertEqual(cache.fingerprint(self.model), cache.fingerprint(restored))
        self.assertEqual(restored.provenance, self.model.provenance)
        self.assertFalse(restored.mano.training)
        self.assertEqual(restored.startup_timings['backend'], 'cache')

    def test_changed_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'config, source asset'):
            cache.restore(SimpleNamespace(startup_timings={}), dict(self.config, mask_step=8), 'cpu')

    def test_runtime_tracking_options_preserve_weight_cache_binding(self):
        for options in ({}, {'stereo_cache_mib': 512, 'skip_reverse_geometry': True,
                             'reuse_tap_alignment': True}):
            restored = SimpleNamespace(startup_timings={})
            with patch.object(cache, '_prepare_imports'):
                cache.restore(restored, dict(self.config, tracking_acceleration=options), 'cpu')
            self.assertEqual(cache.fingerprint(self.model), cache.fingerprint(restored))

    def test_replaced_source_checkpoint_is_rejected(self):
        self.weight.write_bytes(b'new weights')
        with self.assertRaisesRegex(ValueError, 'source asset'):
            cache.restore(SimpleNamespace(startup_timings={}), self.config, 'cpu')

    def test_incomplete_cache_is_rejected(self):
        with (self.path/'modules.pt').open('ab') as f:
            f.write(b'incomplete')
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            cache.restore(SimpleNamespace(startup_timings={}), self.config, 'cpu')

    def test_changed_source_code_is_rejected(self):
        p = self.path/'manifest.json'
        m = json.loads(p.read_text())
        m['sources'] = {'stereohand.slam.startup_cache': 'invalid'}
        p.write_text(json.dumps(m))
        with patch.object(cache, '_prepare_imports'), self.assertRaisesRegex(ValueError, 'source changed'):
            cache.restore(SimpleNamespace(startup_timings={}), self.config, 'cpu')


if __name__ == '__main__':
    unittest.main()
