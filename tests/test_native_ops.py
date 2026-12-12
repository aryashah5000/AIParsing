"""Native migration checks. GPU checks skip when no accelerator is available."""
import unittest

import torch
from torchvision.ops import roi_align as reference_roi_align


@unittest.skipUnless(torch.cuda.is_available(), 'GPU required')
class NativeOperatorTests(unittest.TestCase):
    def test_roi_align_respects_nondefault_stream_in_forward_and_backward(self):
        from maskrcnn_benchmark.ops.roi_align import roi_align

        cpu = torch.randn(2, 3, 16, 16, requires_grad=True)
        rois_cpu = torch.tensor([[0., 1.25, 2.5, 14.5, 13.75], [1., 0., 0., 15., 15.]])
        expected = reference_roi_align(cpu, rois_cpu, (5, 4), 1., 2, False)
        gradient = torch.randn_like(expected)
        expected.backward(gradient)
        source, rois, gpu_gradient = cpu.detach().cuda(), rois_cpu.cuda(), gradient.cuda()
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            torch.cuda._sleep(10000000)
            value = source.clone().requires_grad_()
            actual = roi_align(value, rois, (5, 4), 1., 2, False)
            actual.backward(gpu_gradient)
        stream.synchronize()
        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(value.grad.cpu(), cpu.grad, rtol=1e-4, atol=1e-5)

    def test_focal_loss_respects_nondefault_stream_in_forward_and_backward(self):
        from maskrcnn_benchmark.layers.sigmoid_focal_loss import SigmoidFocalLoss
        from torch.nn import functional as F

        cpu = torch.randn(257, 3, requires_grad=True)
        labels = torch.randint(-1, 4, (257,), dtype=torch.int32)
        onehot = (labels[:, None] == torch.arange(1, 4)[None]).float()
        probability = cpu.sigmoid()
        pt = probability * onehot + (1 - probability) * (1 - onehot)
        expected = (F.binary_cross_entropy_with_logits(cpu, onehot, reduction='none') *
                    (1 - pt).square() * (.25 * onehot + .75 * (1 - onehot)) *
                    (labels[:, None] >= 0)).sum()
        expected.backward()
        source, targets = cpu.detach().cuda(), labels.cuda()
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            torch.cuda._sleep(10000000)
            value = source.clone().requires_grad_()
            actual = SigmoidFocalLoss(2., .25)(value, targets)
            actual.backward()
        stream.synchronize()
        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(value.grad.cpu(), cpu.grad, rtol=1e-4, atol=1e-5)

    def test_nms_waits_for_inputs_on_the_current_stream(self):
        from models.ops import _C as model_ops
        from maskrcnn_benchmark import _C as benchmark_ops

        for ops in (model_ops, benchmark_ops):
            for multiclass in (False, True):
                with self.subTest(library=ops.__name__, multiclass=multiclass):
                    count = 50
                    stream = torch.cuda.Stream()
                    boxes = torch.zeros(count, 4, device='cuda')
                    scores = torch.arange(count, 0, -1, device='cuda', dtype=torch.float32)
                    labels = torch.ones(count, device='cuda')
                    coordinates = torch.arange(count, device='cuda', dtype=torch.float32) * 20
                    target = torch.stack((coordinates, coordinates, coordinates + 5, coordinates + 5), 1)
                    # Prime this stream's allocation pool, then delay its producer.
                    # A kernel incorrectly launched on stream zero sees stale data.
                    with torch.cuda.stream(stream):
                        prime = [torch.zeros(count, 6, device='cuda') for _ in range(100)]
                    torch.cuda.synchronize()
                    del prime
                    with torch.cuda.stream(stream):
                        torch.cuda._sleep(100000000)
                        boxes.copy_(target)
                        keep = (ops.ml_nms(boxes, scores, labels, .5) if multiclass
                                else ops.nms(boxes, scores, .5))
                    stream.synchronize()
                    self.assertEqual(keep.cpu().tolist(), list(range(count)))

    def test_detection_multiclass_nms_matches_reference_across_bitmask_blocks(self):
        from models.ops import _C as model_ops
        from maskrcnn_benchmark import _C as benchmark_ops

        generator = torch.Generator().manual_seed(103)
        for count in (0, 1, 63, 64, 65, 127, 129, 257):
            xy = torch.rand(count, 2, generator=generator) * 40
            boxes = torch.cat((xy, xy + 4 + torch.rand(count, 2, generator=generator) * 30), dim=1)
            scores = torch.randperm(count, generator=generator).float() / max(count, 1)
            labels = torch.randint(1, 4, (count,), generator=generator).float()
            for threshold in (.3, .5, .7):
                order = scores.argsort(descending=True)
                keep = []
                while len(order):
                    first = order[0]
                    keep.append(int(first))
                    rest = order[1:]
                    wh = (torch.minimum(boxes[first, 2:], boxes[rest, 2:]) -
                          torch.maximum(boxes[first, :2], boxes[rest, :2]) + 1).clamp(min=0)
                    intersection = wh.prod(1)
                    areas = (boxes[:, 2:] - boxes[:, :2] + 1).prod(1)
                    iou = intersection / (areas[first] + areas[rest] - intersection)
                    order = rest[(labels[rest] != labels[first]) | (iou <= threshold)]
                for ops in (model_ops, benchmark_ops):
                    with self.subTest(count=count, threshold=threshold, library=ops.__name__):
                        actual = ops.ml_nms(boxes.cuda(), scores.cuda(), labels.cuda(), threshold)
                        # The project deliberately returns indices in input order.
                        self.assertEqual(actual.cpu().tolist(), sorted(keep))

    def test_roi_align_outputs_and_gradients_match_torchvision(self):
        from maskrcnn_benchmark.ops.roi_align import roi_align

        torch.manual_seed(103)
        rois = torch.tensor([
            [0, 1.25, 2.5, 14.5, 13.75], [1, -2., -1., 18., 17.],
            [0, 3., 4., 3.5, 4.5],
        ], device='cuda')
        for aligned in (False, True):
            for sampling in (0, 2):
                with self.subTest(aligned=aligned, sampling=sampling):
                    x = torch.randn(2, 3, 16, 16, device='cuda', requires_grad=True)
                    ref = x.detach().clone().requires_grad_()
                    actual = roi_align(x, rois, (5, 4), 1., sampling, aligned)
                    expected = reference_roi_align(ref, rois, (5, 4), 1., sampling, aligned)
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
                    grad = torch.randn_like(actual)
                    actual.backward(grad)
                    expected.backward(grad)
                    torch.testing.assert_close(x.grad, ref.grad, rtol=1e-4, atol=1e-5)

    def test_both_native_nms_libraries_match_inclusive_box_reference(self):
        from models.ops import _C as model_ops
        from maskrcnn_benchmark import _C as benchmark_ops

        # Legacy NMS uses inclusive pixel boxes (+1 width/height).
        boxes = torch.tensor([[0, 0, 9, 9], [1, 1, 10, 10],
                              [30, 30, 39, 39], [0, 0, 0, 0]], dtype=torch.float32)
        scores = torch.tensor([.9, .8, .7, .6])
        for ops in (model_ops, benchmark_ops):
            cpu = ops.nms(boxes, scores, .5)
            gpu = ops.nms(boxes.cuda(), scores.cuda(), .5).cpu()
            self.assertEqual(cpu.tolist(), [0, 2, 3])
            self.assertEqual(gpu.tolist(), cpu.tolist())


if __name__ == '__main__':
    unittest.main()
