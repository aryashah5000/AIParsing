import copy
import unittest

import torch

from maskrcnn_benchmark.engine.study_runtime import configure_convolution_backend


class ConvolutionBackendTests(unittest.TestCase):
    def setUp(self):
        self.previous = torch.backends.cudnn.enabled
        self.addCleanup(setattr, torch.backends.cudnn, 'enabled', self.previous)

    def test_invalid_backend_cannot_change_configuration(self):
        configure_convolution_backend('aten')
        with self.assertRaises(ValueError):
            configure_convolution_backend('unknown')
        self.assertFalse(torch.backends.cudnn.enabled)
        configure_convolution_backend('miopen')
        self.assertTrue(torch.backends.cudnn.enabled)

    @unittest.skipUnless(torch.cuda.is_available(), 'GPU required')
    def test_native_gpu_convolutions_and_gradients_match_cpu_without_miopen(self):
        torch.manual_seed(103)
        cpu = torch.nn.Sequential(
            torch.nn.Conv2d(3, 4, 3, padding=1),
            torch.nn.Conv2d(4, 4, 3, padding=1, groups=4),
            torch.nn.ConvTranspose2d(4, 2, 4, stride=2, padding=1),
        )
        model = copy.deepcopy(cpu).cuda()
        value = torch.randn(7, 3, 8, 8, requires_grad=True)
        gpu_value = value.detach().cuda().requires_grad_()
        expected = cpu(value)
        expected.square().mean().backward()
        configure_convolution_backend('aten')
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            observed = model(gpu_value)
            observed.square().mean().backward()
            torch.cuda.synchronize()
        torch.testing.assert_close(observed.cpu(), expected, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(gpu_value.grad.cpu(), value.grad, rtol=1e-4, atol=1e-5)
        for actual, reference in zip(model.parameters(), cpu.parameters()):
            self.assertTrue(actual.is_cuda)
            self.assertTrue(actual.grad.is_cuda)
            torch.testing.assert_close(actual.grad.cpu(), reference.grad, rtol=1e-4, atol=1e-5)
        calls = [row.key.lower() for row in profile.key_averages()]
        self.assertFalse(any('miopen' in name for name in calls), calls)
        self.assertTrue(any('slow_conv' in name or 'depthwise' in name for name in calls), calls)

    def test_backend_configuration_preserves_state_and_rng(self):
        model = torch.nn.Conv2d(3, 4, 3)
        saved = {name: value.clone() for name, value in model.state_dict().items()}
        rng = torch.get_rng_state().clone()
        configure_convolution_backend('aten')
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, saved[name], rtol=0, atol=0)
