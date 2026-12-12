import copy
import unittest

import torch

from models.ops.nonlocal2d import NonLocal2d


class NonLocalStabilityTests(unittest.TestCase):
    def test_scaled_attention_avoids_overflow_in_unscaled_dot_product(self):
        layer = NonLocal2d(32, 32, 32, use_maxpool=False, use_gn=True)
        with torch.no_grad():
            for conv in (layer.theta, layer.phi, layer.g, layer.out):
                conv.weight.copy_(torch.eye(32).reshape(32, 32, 1, 1))
                conv.bias.zero_()
        value = torch.full((1, 32, 2, 2), 4e18)
        reference = copy.deepcopy(layer).double()(value.double()).float()
        output = layer(value)
        self.assertTrue(torch.isfinite(output).all())
        torch.testing.assert_close(output, reference, rtol=1e-5, atol=0)

    def test_scaled_attention_preserves_normal_forward_and_gradients(self):
        torch.manual_seed(103)
        layer = NonLocal2d(32, 32, 32, use_gn=True).double()
        reference = copy.deepcopy(layer)
        value = torch.randn(2, 32, 4, 4, dtype=torch.float64, requires_grad=True)
        other = value.detach().clone().requires_grad_()
        theta = reference.theta(other).flatten(2).transpose(1, 2)
        pooled = reference.pool(other)
        phi = reference.phi(pooled).flatten(2)
        g = reference.g(pooled).flatten(2)
        probabilities = (torch.matmul(theta, phi) * (32 ** -.5)).softmax(-1)
        gathered = torch.matmul(g, probabilities.transpose(1, 2)).reshape_as(other)
        expected = reference.gn(reference.out(gathered)) + other
        output = layer(value)
        torch.testing.assert_close(output, expected)
        output.square().mean().backward()
        expected.square().mean().backward()
        torch.testing.assert_close(value.grad, other.grad)
        for actual, expected_parameter in zip(layer.parameters(), reference.parameters()):
            torch.testing.assert_close(actual.grad, expected_parameter.grad)
