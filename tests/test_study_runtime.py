import copy
import random
import unittest

import numpy as np
import torch

from maskrcnn_benchmark.data.build import make_batch_data_sampler
from maskrcnn_benchmark.engine.study_runtime import (
    grouped_metrics, paired_loader, restore_rng, rng_state, seed_all, select_checkpoints,
)
from maskrcnn_benchmark.engine.trainer import NonFiniteError, _check_finite


class AugmentedData(torch.utils.data.Dataset):
    def __len__(self):
        return 9

    def __getitem__(self, index):
        return torch.tensor([float(index), random.random(), np.random.random()])


def loader(completed=0):
    data = AugmentedData()
    batches = make_batch_data_sampler(data, torch.utils.data.RandomSampler(data), [], 2, 8, 0)
    base = torch.utils.data.DataLoader(data, batch_sampler=batches, num_workers=0)
    return paired_loader(base, 103, completed)


class StudyRuntimeTests(unittest.TestCase):
    def test_failure_retains_cpu_values_without_suppressing_guard(self):
        with self.assertRaises(NonFiniteError) as raised:
            _check_finite([('bad', torch.tensor(float('nan'))), ('good', torch.tensor(2.))],
                          'loss', 9, 'cpu')
        details = raised.exception.diagnostics
        self.assertEqual(details['gpu_invalid_names'], ['bad'])
        self.assertEqual(details['local_cpu_values'][0]['scalar'], 'nan')
        self.assertFalse(details['local_cpu_values'][0]['finite'])
        self.assertEqual(details['local_cpu_values'][1]['scalar'], 2.)
        self.assertTrue(torch.isnan(raised.exception.cpu_tensors['bad']))

    def test_numerical_failure_rolls_back_forward_buffers_and_random_state(self):
        from maskrcnn_benchmark.engine.study_runtime import StepRecovery

        model = torch.nn.BatchNorm1d(2)
        seed_all(77)
        before = copy.deepcopy(model.state_dict())
        expected_rng = rng_state()
        with self.assertRaises(NonFiniteError):
            with StepRecovery(model):
                random.random()
                np.random.random()
                value = model(torch.randn(3, 2))
                _check_finite([('loss', value.sum() * float('nan'))], 'loss', 1, 'cpu')
        for key, tensor in before.items():
            self.assertTrue(torch.equal(tensor, model.state_dict()[key]))
        self.assertTrue(torch.equal(expected_rng['torch'], rng_state()['torch']))
        self.assertEqual(expected_rng['python'], rng_state()['python'])
        self.assertTrue(np.array_equal(expected_rng['numpy'][1], rng_state()['numpy'][1]))

    def test_resume_reproduces_actual_augmented_batches_dropout_and_optimizer(self):
        seed_all(17)
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(.4), torch.nn.Linear(4, 1))
        optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 3, gamma=.5)
        it = iter(loader())

        def update(batch):
            optimizer.zero_grad()
            model(batch).square().mean().backward()
            optimizer.step()
            scheduler.step()

        for _ in range(3):
            update(next(it))
        saved = copy.deepcopy(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                   scheduler=scheduler.state_dict(), rng=rng_state()))
        expected_batches = []
        for batch in it:
            expected_batches.append(batch.clone())
            update(batch)
        expected = copy.deepcopy(model.state_dict())
        seed_all(999)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        resumed = iter(loader(3))
        restore_rng(saved['rng'])
        for batch, expected_batch in zip(resumed, expected_batches):
            self.assertTrue(torch.equal(batch, expected_batch))
            update(batch)
        for key, tensor in expected.items():
            self.assertTrue(torch.equal(model.state_dict()[key], tensor), key)

    def test_selection_uses_best_baseline_disability_then_unrounded_common_floor(self):
        def row(i, disability, common):
            return dict(iteration=i, metrics=dict(miou=dict(disability=disability, common=common)))
        baseline = [row(10, .1, .4), row(20, .2, .35), row(30, .18, .45)]
        candidate = [row(10, .25, .35 - 1e-12), row(20, .21, .35), row(30, .23, .36)]
        result = select_checkpoints(baseline, candidate)
        self.assertEqual(result['baseline']['iteration'], 20)
        self.assertEqual(result['candidate']['iteration'], 30)
        self.assertTrue(result['success'])
        self.assertFalse(result['candidate_feasibility'][0]['feasible'])
        for value in candidate:
            value['metrics']['miou']['common'] = .3
        self.assertIsNone(select_checkpoints(baseline, candidate)['candidate'])
        with self.assertRaises(ValueError):
            select_checkpoints(baseline, candidate[:-1])

    def test_group_metrics_keep_zero_union_policy_and_metadata_order(self):
        names = ['_background_'] + ['common%d' % i for i in range(27)] + ['part%d-pro' % i for i in range(34)]
        hist = np.zeros((62, 62), dtype=np.int64)
        hist[0, 0] = 10
        hist[1, 1] = 5
        hist[28, 28] = 2
        hist[28, 0] = 2
        result = grouped_metrics(hist, names)
        self.assertEqual(result['miou']['common'], 1.)
        self.assertEqual(result['miou']['disability'], .5)
        self.assertEqual(result['observed_classes']['disability'], ['part0-pro'])
        self.assertIsNone(result['per_class_iou']['part1-pro'])
