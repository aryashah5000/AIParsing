import unittest
from types import SimpleNamespace

import torch

from tools.run_fresh_study import take_step
from maskrcnn_benchmark.engine.trainer import NonFiniteError


class Images:
    tensors = torch.zeros(1, 3, 2, 2)

    def to(self, device):
        return self


class LargeGradientModel(torch.nn.Module):
    def __init__(self, coefficient):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(4))
        self.coefficient = coefficient
        self.ParsingHead = SimpleNamespace(loss_evaluator=SimpleNamespace(last_components={}))

    def forward(self, images, targets):
        return {'loss': self.weight.sum() * self.coefficient}


class GradientLimitTests(unittest.TestCase):
    def test_real_training_step_caps_gradient_before_optimizer(self):
        model = LargeGradientModel(100.)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 100)
        record = take_step(model, optimizer, scheduler, (Images(), [], [7]), 1,
                           max_grad_norm=2.)
        torch.testing.assert_close(model.weight, torch.full((4,), .9))
        self.assertAlmostEqual(record['gradient_norm'], 200.)
        self.assertEqual(scheduler.last_epoch, 1)

    def test_disabling_limit_preserves_optimizer_update(self):
        model = LargeGradientModel(100.)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 100)
        record = take_step(model, optimizer, scheduler, (Images(), [], [7]), 1)
        torch.testing.assert_close(model.weight, torch.full((4,), -9.))
        self.assertAlmostEqual(record['gradient_norm'], 200.)

    def test_nonfinite_global_norm_stops_before_optimizer(self):
        model = LargeGradientModel(1e20)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 100)
        with self.assertRaises(NonFiniteError):
            take_step(model, optimizer, scheduler, (Images(), [], [7]), 1,
                      max_grad_norm=2.)
        torch.testing.assert_close(model.weight, torch.ones(4))
        self.assertEqual(scheduler.last_epoch, 0)
