import unittest
from types import SimpleNamespace
import torch
from stereohand.slam.hand_encoder_precision import HandEncoderPrecision


class Provider(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(8, 4)

    def encode_crops(self, x):
        return self.layer(x)


class PrecisionTests(unittest.TestCase):
    def test_default_is_unchanged(self):
        p = Provider().eval()
        original = p.encode_crops
        policy = HandEncoderPrecision(p)
        self.assertEqual(p.encode_crops, original)
        self.assertEqual(policy.stats(), {'precision': 'fp32', 'calls': 0})

    def test_restoration_and_validation(self):
        p = Provider().eval()
        original = p.encode_crops
        for _ in range(2):
            policy = HandEncoderPrecision(p, 'bf16')
            with torch.no_grad(), self.assertRaisesRegex(RuntimeError, 'CUDA device'):
                p.encode_crops(torch.ones(2, 8))
            policy.close()
            policy.close()
            self.assertEqual(p.encode_crops, original)
        with self.assertRaises(ValueError):
            HandEncoderPrecision(p, 'fp16')

    def test_training_rejected(self):
        p = Provider()
        policy = HandEncoderPrecision(p, 'bf16')
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, 'eval mode'):
            p.encode_crops(torch.ones(2, 8))
        policy.close()

    def test_shared_model_reconfiguration(self):
        from stereohand.slam.shared_heads import SharedHeads
        model = SharedHeads.__new__(SharedHeads)
        provider = Provider().eval()
        original = provider.encode_crops
        model.mano = SimpleNamespace(hand_feature_provider=provider)
        model.stereo = SimpleNamespace()
        model.pi3 = SimpleNamespace()
        model.configure_tracking_acceleration({'hand_encoder_precision': 'bf16'})
        self.assertEqual(model.tracking_acceleration_stats()['hand_encoder']['precision'], 'bf16')
        with self.assertRaises(ValueError):
            model.configure_tracking_acceleration({'hand_encoder_precision': 'fp16'})
        self.assertEqual(model.hand_encoder_precision.precision, 'bf16')
        model.configure_tracking_acceleration({})
        self.assertEqual(provider.encode_crops, original)
        self.assertEqual(model.tracking_acceleration_stats()['hand_encoder']['precision'], 'fp32')

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'CUDA BF16 required')
    def test_cuda_scope_and_unchanged_weights(self):
        torch.manual_seed(123)
        p = Provider().cuda().eval().requires_grad_(False)
        saved = {k:v.clone() for k,v in p.state_dict().items()}
        x = torch.randn(2, 8, device='cuda')
        original = p.encode_crops
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            expected = original(x).float()
        policy = HandEncoderPrecision(p, 'bf16')
        with torch.no_grad():
            actual = p.encode_crops(x)
            self.assertFalse(torch.is_autocast_enabled('cuda'))
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for k,v in p.state_dict().items():
            torch.testing.assert_close(v, saved[k], rtol=0, atol=0)
        self.assertEqual(policy.calls, 1)
        policy.close()


if __name__ == '__main__':
    unittest.main()
