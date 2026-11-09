import unittest
from types import SimpleNamespace
import torch
from stereohand.slam.image_encoder_cache import ImageEncoderCache


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.weight = torch.nn.Parameter(torch.ones(1)); self.sizes = []
    def forward(self, x, is_training):
        self.sizes.append(len(x))
        return {'x_norm_patchtokens': x.flatten(2).transpose(1, 2)*self.weight}


class EncoderCacheTests(unittest.TestCase):
    def fixture(self, mib=1):
        encoder = Encoder().eval()
        return SimpleNamespace(encoder=encoder, image_mean=torch.zeros(3), image_std=torch.ones(3)), ImageEncoderCache(mib)

    def test_hits_order_owned_storage_and_partial_batch(self):
        m, c = self.fixture(); x = torch.arange(48.).reshape(4, 3, 2, 2)
        c.keys = [b'a', b'b']; c(m, x)
        c.keys = [b'b', b'a']; y = c(m, x[[2, 3, 0, 1]])['x_norm_patchtokens']
        self.assertTrue(torch.equal(y, x[[2, 3, 0, 1]].flatten(2).transpose(1, 2)))
        y.zero_(); self.assertTrue(c(m, x)['x_norm_patchtokens'].any())
        c.keys = [b'a', b'c']; c(m, x)
        self.assertEqual(m.encoder.sizes, [4, 4])
        self.assertEqual(c.skipped_batches, 2)

    def test_weight_and_normalization_change_invalidate(self):
        m, c = self.fixture(); x = torch.ones(2, 3, 2, 2); c.keys = [b'a']; c(m, x)
        with torch.no_grad(): m.encoder.weight.add_(1)
        self.assertTrue((c(m, x)['x_norm_patchtokens'] == 2).all())
        m.image_mean.add_(1); c(m, x)
        self.assertEqual(c.invalidations, 2)

    def test_capacity_and_disabled(self):
        m, c = self.fixture(48/1024**2); c.keys = [b'a']; c(m, torch.ones(2, 3, 2, 2))
        self.assertEqual(c.bytes, 48); self.assertEqual(c.evictions, 1)
        m, c = self.fixture(0); c.keys = [b'a']; c(m, torch.ones(2, 3, 2, 2))
        self.assertEqual(len(c.entries), 0)


if __name__ == '__main__': unittest.main()
