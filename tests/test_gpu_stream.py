import unittest

import torch
from maskrcnn_benchmark.engine.study_runtime import configure_gpu_stream


class GPUStreamTests(unittest.TestCase):
    def test_invalid_mode_is_rejected_before_gpu_access(self):
        with self.assertRaises(ValueError):
            configure_gpu_stream('unknown')

    @unittest.skipUnless(torch.cuda.is_available(), 'GPU required')
    def test_selects_dedicated_stream_without_advancing_rng(self):
        previous = torch.cuda.current_stream()
        cpu_rng = torch.get_rng_state().clone()
        gpu_rng = torch.cuda.get_rng_state().clone()
        try:
            chosen = configure_gpu_stream('dedicated')
            self.assertNotEqual(chosen.cuda_stream, torch.cuda.default_stream().cuda_stream)
            self.assertEqual(torch.cuda.current_stream().cuda_stream, chosen.cuda_stream)
            self.assertTrue(torch.equal(cpu_rng, torch.get_rng_state()))
            self.assertTrue(torch.equal(gpu_rng, torch.cuda.get_rng_state()))
            configure_gpu_stream('default')
            self.assertEqual(torch.cuda.current_stream().cuda_stream,
                             torch.cuda.default_stream().cuda_stream)
        finally:
            torch.cuda.synchronize()
            torch.cuda.set_stream(previous)
