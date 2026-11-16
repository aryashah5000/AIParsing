import unittest
from unittest.mock import patch

import numpy as np
import torch
import cv2

from maskrcnn_benchmark.config import cfg
from maskrcnn_benchmark.modeling.roi_heads.parsing_head.inference import parsing_results
from maskrcnn_benchmark.structures.bounding_box import BoxList


def dense_reference(probabilities, boxes, semseg=None):
    """Original dense-score algorithm, restricted to small parity fixtures."""
    image_width, image_height = boxes.size
    _, channels, height, width = probabilities.shape
    if semseg is not None:
        semseg = cv2.resize(semseg, (image_width, image_height), interpolation=cv2.INTER_LINEAR)
    result = []
    for probability, coordinates in zip(probabilities, boxes.bbox.numpy()):
        center = (coordinates[:2] + coordinates[2:]) / 2
        half = (coordinates[2:] - coordinates[:2]) / 2
        half *= np.array([(width + 2.) / width, (height + 2.) / height])
        x0, y0, x1, y1 = np.concatenate((center - half, center + half)).astype(np.int32)
        scores = cv2.resize(np.pad(probability.transpose(1, 2, 0), ((1, 1), (1, 1), (0, 0))),
                            (int(x1 - x0 + 1), int(y1 - y0 + 1)), interpolation=cv2.INTER_LINEAR)
        left, top = max(x0, 0), max(y0, 0)
        right, bottom = min(x1 + 1, image_width), min(y1 + 1, image_height)
        crop = (slice(top - y0, bottom - y0), slice(left - x0, right - x0))
        if semseg is not None:
            foreground = scores.argmax(axis=2)[crop] > 0
            scores[crop] += semseg[top:bottom, left:right] * foreground[:, :, None] * cfg.AIParsing.SEMSEG_FUSE_WEIGHT
        labels = np.zeros((image_height, image_width), dtype=np.uint8)
        labels[top:bottom, left:right] = scores.argmax(axis=2)[crop]
        result.append(labels)
    return result


class ParsingProjectionTests(unittest.TestCase):
    def test_projection_matches_dense_reference_with_clipping_and_semantic_fusion(self):
        random = np.random.RandomState(21)
        probabilities = random.rand(3, 5, 5, 7).astype(np.float32)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        boxes = BoxList(torch.tensor([[-2., -3., 15., 17.], [8., 7., 39., 28.],
                                     [22., -1., 35., 21.]]), (32, 24))
        for semseg in (None, random.rand(11, 17, 5).astype(np.float32)):
            expected = dense_reference(probabilities, boxes, semseg)
            actual = parsing_results(probabilities, boxes, semseg)
            for reference, mask in zip(expected, actual):
                np.testing.assert_array_equal(mask, reference)

    def test_equal_scores_choose_lowest_class_id(self):
        probabilities = np.ones((1, 62, 8, 8), dtype=np.float32)
        boxes = BoxList(torch.tensor([[0., 0., 31., 31.]]), (32, 32))
        self.assertFalse(np.any(parsing_results(probabilities, boxes)[0]))

    def test_all_62_class_score_planes_preserve_the_dense_mask(self):
        random = np.random.RandomState(9)
        probabilities = random.rand(2, 62, 8, 8).astype(np.float32)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        boxes = BoxList(torch.tensor([[0., 0., 18., 22.], [-3., 2., 14., 25.]]), (19, 23))
        for actual, expected in zip(parsing_results(probabilities, boxes), dense_reference(probabilities, boxes)):
            np.testing.assert_array_equal(actual, expected)

    def test_large_image_does_not_allocate_a_full_image_class_score_cube(self):
        probabilities = np.zeros((1, 62, 8, 8), dtype=np.float32)
        probabilities[:, 1] = 1
        boxes = BoxList(torch.tensor([[0., 0., 63., 63.]]), (5849, 5760))
        allocate_zeros = np.zeros

        def bounded_zeros(shape, *args, **kwargs):
            if len(shape) == 3 and np.prod(shape) > 64 * 1024 * 1024:
                raise MemoryError('Projection attempted a full-image class score cube')
            return allocate_zeros(shape, *args, **kwargs)

        with patch.object(np, 'zeros', side_effect=bounded_zeros):
            result = parsing_results(probabilities, boxes)[0]
        self.assertEqual(result.shape, (5760, 5849))
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result[20, 20], 1)
        self.assertEqual(result[-1, -1], 0)


if __name__ == '__main__':
    unittest.main()
