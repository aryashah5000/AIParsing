import unittest
import torch
from torch.nn import functional as F

from maskrcnn_benchmark.config import cfg
from maskrcnn_benchmark.layers.parsing_objective import frequency_weights
from maskrcnn_benchmark.modeling.matcher import Matcher
from maskrcnn_benchmark.modeling.roi_heads.parsing_head.loss import ParsingHeadLossComputation
from maskrcnn_benchmark.structures.bounding_box import BoxList


class ParsingObjectiveTests(unittest.TestCase):
    def test_frequency_rule_uses_metadata_order_and_all_disability_classes(self):
        names = ['_background_'] + ['common%d' % i for i in range(27)] + ['part%d-pro' % i for i in range(34)]
        counts = [100] * 62
        counts[28], counts[29], counts[30] = 1, 25, 400
        weights = frequency_weights(names, counts)
        self.assertEqual(weights[:28], [1.] * 28)
        self.assertEqual(weights[28:31], [3., 2., 1.])
        permutation = list(reversed(range(1, 62)))
        shuffled = frequency_weights([names[0]] + [names[i] for i in permutation],
                                     [counts[0]] + [counts[i] for i in permutation])
        self.assertEqual(shuffled, [weights[0]] + [weights[i] for i in permutation])
        with self.assertRaises(ValueError):
            frequency_weights(names, [0] + counts[1:])

    def test_actual_loss_normalizes_valid_target_weights_and_changes_only_ce_lovasz(self):
        saved = cfg.clone()
        self.addCleanup(lambda: (cfg.clear(), cfg.update(saved)))
        cfg.AIParsing.CE_MULTIPLIER = 1.25
        cfg.AIParsing.LOVASZ_MULTIPLIER = .75
        cfg.AIParsing.CE_WEIGHTS_FILE = ''
        evaluator = ParsingHeadLossComputation(Matcher(.5, .5, False), (2, 2), False)
        evaluator.ce_weights = torch.tensor([1., 3.])
        labels = torch.tensor([[[0, 1], [255, 1]]])
        proposal = BoxList(torch.tensor([[0., 0., 1., 1.]]), (2, 2))
        proposal.add_field('parsing_targets', labels)
        evaluator.positive_proposals = [proposal]
        logits = torch.tensor([[[[2., -1.], [1., 1.]], [[0., 2.], [3., 0.]]]], requires_grad=True)
        edges = torch.zeros(1, 2, 2, 2, requires_grad=True)
        ce, lovasz, boundary = evaluator(logits, edges)
        logp = logits.log_softmax(1)
        expected = (-logp[0, 0, 0, 0] - 3*logp[0, 1, 0, 1] - 3*logp[0, 1, 1, 1]) / 7
        torch.testing.assert_close(ce, expected * 1.25 * cfg.AIParsing.LOSS_WEIGHT)
        torch.testing.assert_close(evaluator.last_components['ce_raw'], expected)
        torch.testing.assert_close(lovasz, evaluator.last_components['lovasz_raw'] * .75 * cfg.AIParsing.LOSS_WEIGHT)
        torch.testing.assert_close(boundary, evaluator.last_components['boundary_raw'] * cfg.AIParsing.LOSS_WEIGHT)
        (ce + lovasz + boundary).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(torch.isfinite(edges.grad).all())
        self.assertTrue(torch.equal(logits.grad[:, :, 1, 0], torch.zeros_like(logits.grad[:, :, 1, 0])))
