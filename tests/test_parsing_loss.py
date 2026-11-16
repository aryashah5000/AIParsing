import unittest

import torch

from maskrcnn_benchmark.config import cfg
from maskrcnn_benchmark.modeling.matcher import Matcher
from maskrcnn_benchmark.modeling.roi_heads.parsing_head.loss import ParsingHeadLossComputation
from maskrcnn_benchmark.structures.bounding_box import BoxList
from utils.data.structures.parsing import Parsing


def compute_losses(label=1, regions=4, device='cpu', parsingiou_on=True, positive=True):
    proposals = BoxList(torch.tensor([[0., 0., 7., 7.]] * regions), (8, 8))
    proposals.add_field('labels', torch.full((regions,), int(positive), dtype=torch.int64))
    target = BoxList(torch.tensor([[0., 0., 7., 7.]]), (8, 8))
    target.add_field('labels', torch.ones(1, dtype=torch.int64))
    mask = label.unsqueeze(0) if torch.is_tensor(label) else torch.full((1, 8, 8), label, dtype=torch.uint8)
    target.add_field('parsing', Parsing(mask, (8, 8)))
    evaluator = ParsingHeadLossComputation(Matcher(0.5, 0.5, False), (4, 4), parsingiou_on)
    evaluator.resample([proposals.to(device)], [target.to(device)])
    parsing = torch.zeros((regions, cfg.AIParsing.NUM_PARSING, 4, 4), requires_grad=True, device=device)
    edges = torch.zeros((regions, 2, 4, 4), requires_grad=True, device=device)
    return evaluator(parsing, edges), parsing, edges


class ParsingLossTests(unittest.TestCase):
    def setUp(self):
        original_classes = cfg.AIParsing.NUM_PARSING
        cfg.AIParsing.NUM_PARSING = 2
        self.addCleanup(setattr, cfg.AIParsing, 'NUM_PARSING', original_classes)

    def test_uniform_regions_have_finite_losses_and_gradients(self):
        for device in ('cpu', 'cuda') if torch.cuda.is_available() else ('cpu',):
            with self.subTest(device=device):
                losses, parsing, edges = compute_losses(device=device)
                self.assertTrue(all(torch.isfinite(loss).item() for loss in losses[:3]))
                self.assertAlmostEqual(losses[2].item(), 0.6931471805599453 * cfg.AIParsing.LOSS_WEIGHT, places=5)
                sum(losses[:3]).backward()
                self.assertTrue(torch.isfinite(parsing.grad).all().item())
                self.assertTrue(torch.isfinite(edges.grad).all().item())

    def test_ignored_regions_have_zero_losses_and_finite_gradients(self):
        losses, parsing, edges = compute_losses(label=255, parsingiou_on=False)
        self.assertTrue(all(loss.ndim == 0 and loss.item() == 0 for loss in losses[:3]))
        sum(losses[:3]).backward()
        self.assertTrue(torch.isfinite(parsing.grad).all().item())
        self.assertTrue(torch.isfinite(edges.grad).all().item())

    def test_single_region_retains_its_batch_dimension(self):
        losses, parsing, edges = compute_losses(regions=1)
        sum(losses[:3]).backward()
        self.assertTrue(torch.isfinite(edges.grad).all().item())

    def test_partially_ignored_regions_have_finite_iou_targets(self):
        mask = torch.ones((8, 8), dtype=torch.uint8)
        mask[:4] = 255
        losses, parsing, edges = compute_losses(label=mask)
        self.assertTrue(torch.isfinite(losses[3]).all().item())
        sum(losses[:3]).backward()
        self.assertTrue(torch.isfinite(parsing.grad).all().item())
        self.assertTrue(torch.isfinite(edges.grad).all().item())

    def test_no_supervised_regions_skip_parsing_and_quality_losses(self):
        for options in ({'label': 255}, {'regions': 1, 'positive': False}):
            with self.subTest(options=options):
                losses, parsing, edges = compute_losses(**options)
                self.assertEqual([loss.item() for loss in losses[:3]], [0, 0, 0])
                self.assertEqual(losses[3].numel(), 0)
                sum(losses[:3]).backward()
                self.assertTrue(torch.isfinite(parsing.grad).all().item())
                self.assertTrue(torch.isfinite(edges.grad).all().item())

    def test_one_valid_pixel_among_ignored_pixels_keeps_scalar_losses(self):
        mask = torch.full((8, 8), 255, dtype=torch.uint8)
        mask[5, 5] = 1
        losses, parsing, edges = compute_losses(label=mask, regions=1)
        self.assertTrue(all(loss.ndim == 0 and torch.isfinite(loss).item() for loss in losses[:3]))
        sum(losses[:3]).backward()
        self.assertTrue(torch.isfinite(parsing.grad).all().item())
        self.assertTrue(torch.isfinite(edges.grad).all().item())


class ParsingHeadContractTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), 'Requires rebuilt CUDA operators')
    def test_inference_head_returns_the_detector_three_part_contract(self):
        from maskrcnn_benchmark.modeling.roi_heads.parsing_head.parsing_head import ParsingHead

        saved = cfg.clone()

        def restore():
            cfg.clear()
            cfg.update(saved)

        self.addCleanup(restore)
        cfg.merge_from_file('configs/InclusiveHuman10k/InclusiveHuman10k_AIParsing_R101_early_stopping.yaml')
        head = ParsingHead(256, [0.25, 0.125, 0.0625, 0.03125]).cuda().eval()
        features = [torch.zeros((1, 256, size, size), device='cuda') for size in (16, 8, 4, 2)]
        proposal = BoxList(torch.tensor([[0., 0., 31., 31.]], device='cuda'), (64, 64))
        proposal.add_field('scores', torch.ones(1, device='cuda'))
        proposal.add_field('labels', torch.ones(1, dtype=torch.int64, device='cuda'))
        with torch.no_grad():
            result = head(features, [proposal])
        self.assertEqual(len(result), 3)
        self.assertEqual(len(result[1]), 1)


if __name__ == '__main__':
    unittest.main()
