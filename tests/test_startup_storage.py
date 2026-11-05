from types import SimpleNamespace
import unittest
import torch
from stereohand.slam.startup_cache import COMPONENTS, fingerprint
from stereohand.slam.startup_storage import pack_storage


class StartupStorageTests(unittest.TestCase):
    def test_values_layout_buffers_and_shared_parameters_are_preserved(self):
        m = SimpleNamespace(matching_token=torch.randn(1, 3))
        for name in COMPONENTS:
            layer = torch.nn.Linear(3, 2).eval().requires_grad_(False)
            layer.register_buffer('integer', torch.tensor(1))
            layer.register_buffer('mean', torch.randn(1, 3, 1, 1), persistent=False)
            layer.register_buffer('transposed', torch.randn(2, 3).T)
            setattr(m, name, layer)
        m.mask.weight = m.mano.weight
        before = fingerprint(m)
        layouts = {name: [(v.shape, v.stride()) for v in list(getattr(m, name).parameters())+list(getattr(m, name).buffers())] for name in COMPONENTS}
        report = pack_storage(m)
        self.assertEqual(before, fingerprint(m))
        self.assertIs(m.mask.weight, m.mano.weight)
        self.assertEqual(m.pi3.weight.untyped_storage().data_ptr(), m.mano.weight.untyped_storage().data_ptr())
        self.assertEqual(report['skipped_noncontiguous_or_empty'], len(COMPONENTS))
        for name in COMPONENTS:
            after = [(v.shape, v.stride()) for v in list(getattr(m, name).parameters())+list(getattr(m, name).buffers())]
            self.assertEqual(layouts[name], after)
        # Different parameters share a storage, but never overlapping elements.
        original = m.mano.weight.clone()
        m.pi3.weight.zero_()
        torch.testing.assert_close(m.mano.weight, original)


if __name__ == '__main__':
    unittest.main()
