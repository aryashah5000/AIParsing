"""Exercise the runner's four recipes through the real parsing loss."""
import json
from pathlib import Path
import unittest

import torch
from torch.nn import functional as F

from maskrcnn_benchmark.config import cfg
from maskrcnn_benchmark.modeling.matcher import Matcher
from maskrcnn_benchmark.modeling.roi_heads.parsing_head.loss import ParsingHeadLossComputation
from maskrcnn_benchmark.structures.bounding_box import BoxList
from tools.run_fresh_study import configure


class StudyVariantObjectiveTests(unittest.TestCase):
    def test_four_variants_isolate_weighting_and_balance(self):
        saved = cfg.clone()
        self.addCleanup(lambda: (cfg.clear(), cfg.update(saved)))
        root = Path('InclusiveHuman-10K-aiparsing').resolve()
        record = json.loads((root / 'annotations/train_ce_weights.json').read_text())
        weights = torch.tensor(record['weights'], dtype=torch.float32)
        rare = int(weights.argmax())
        targets = torch.tensor([[[0, rare], [255, 1]]])
        logits = torch.linspace(-2., 2., 62 * 4).reshape(1, 62, 2, 2).requires_grad_()
        edges = torch.zeros(1, 2, 2, 2, requires_grad=True)
        losses = {}
        expected = dict(baseline=(False, 1., 1.), combined=(True, 1.25, .75),
                        weighting_only=(True, 1., 1.), balance_only=(False, 1.25, .75))
        for variant, (weighted, ce_scale, lovasz_scale) in expected.items():
            with self.subTest(variant=variant):
                configure(variant, 1, 60000, .001, [40000, 50000], 500, root, box_loss='iou')
                evaluator = ParsingHeadLossComputation(Matcher(.5, .5, False), (2, 2), False)
                proposal = BoxList(torch.tensor([[0., 0., 1., 1.]]), (2, 2))
                proposal.add_field('parsing_targets', targets)
                evaluator.positive_proposals = [proposal]
                actual = evaluator(logits, edges)
                reference = F.cross_entropy(logits, targets, weight=weights if weighted else None,
                                            ignore_index=255, reduction='mean')
                torch.testing.assert_close(actual[0], reference * 2 * ce_scale)
                torch.testing.assert_close(actual[1], evaluator.last_components['lovasz_raw'] * 2 * lovasz_scale)
                torch.testing.assert_close(actual[2], evaluator.last_components['boundary_raw'] * 2)
                gradients = torch.autograd.grad(sum(actual), (logits, edges), retain_graph=True)
                self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
                self.assertTrue((gradients[0][:, :, 1, 0] == 0).all())
                losses[variant] = tuple(value.detach() for value in actual)
        torch.testing.assert_close(losses['weighting_only'][1], losses['baseline'][1])
        torch.testing.assert_close(losses['balance_only'][0], losses['baseline'][0] * 1.25)
        torch.testing.assert_close(losses['combined'][0], losses['weighting_only'][0] * 1.25)
        for variant in losses:
            torch.testing.assert_close(losses[variant][2], losses['baseline'][2])


if __name__ == '__main__':
    unittest.main()
