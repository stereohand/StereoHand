import unittest
import torch
from stereohand.hand_results import MotionScores
from stereohand.slam.loop_conversion import convert_loop_factors
from stereohand.slam.settings import BASE, gate_key


class ConversionTests(unittest.TestCase):
    def check_device(self, device):
        spec = dict(BASE, hand=False)
        source = torch.ones(2, 1, 8, 3, device=device)
        target = source.clone()
        target[0, 0, :, 2] = torch.tensor([1., .02, 31., float('nan'), 2., 2., 2., 2.], device=device)
        valid = torch.ones(2, 1, 8, dtype=torch.bool, device=device)
        canonical = {10: (source, valid), 20: (target, valid)}
        dynamic = {10: torch.zeros(2, 8, dtype=torch.bool, device=device),
                   20: torch.zeros(2, 8, dtype=torch.bool, device=device)}
        dynamic[10][0, 2] = True; dynamic[20][0, 0] = True
        raw = torch.arange(56, device=device, dtype=torch.float32).reshape(8, 7)
        raw[:, 3] = torch.arange(7, -1, -1, device=device); raw[:, 4] = 0
        flags = torch.full((8,), 63, dtype=torch.uint8, device=device); flags[1] ^= 16
        item = dict(source=0, target=2, data=raw, source_index=torch.arange(8, device=device),
                    flags=flags, stereo_gates={gate_key(spec): torch.ones(8, dtype=torch.bool, device=device)})
        output = convert_loop_factors({'factors': [item]}, [10, 20], canonical, MotionScores(dynamic), spec, 8)
        expected = raw[[0, 3]].cpu().clone(); expected[:, :3] = 1.; expected[:, 5] = torch.tensor([2., 2.]).log()
        self.assertEqual(output[0, 2].data.device.type, 'cpu')
        self.assertTrue(torch.equal(output[0, 2].data, expected))
        self.assertEqual(raw[0, 0].item(), 0.)

    def test_cpu(self): self.check_device('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda(self): self.check_device('cuda')


if __name__ == '__main__': unittest.main()
