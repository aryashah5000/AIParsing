import json
import os
import tempfile
import unittest

import cv2
import numpy as np
import torch

from maskrcnn_benchmark.data.collate_batch import BatchCollator
from maskrcnn_benchmark.data.datasets.coco import COCODataset
from maskrcnn_benchmark.data.transforms.transforms import Compose, RandomHorizontalFlip, ToTensor


class SpawnedParsingLoaderTests(unittest.TestCase):
    def load_flipped(self, dataset_name, mask, parsing_names=None):
        with tempfile.TemporaryDirectory() as directory:
            root = os.path.join(directory, dataset_name, 'train_img')
            masks = os.path.join(directory, dataset_name, 'train_parsing')
            os.makedirs(root)
            os.makedirs(masks)
            cv2.imwrite(os.path.join(root, 'person.jpg'), np.zeros((8, 8, 3), dtype=np.uint8))
            cv2.imwrite(os.path.join(masks, 'person.png'), mask)
            annotations = {
                'images': [{'id': 1, 'file_name': 'person.jpg', 'width': 8, 'height': 8}],
                'categories': [{'id': 1, 'name': 'person'}],
                'annotations': [{'id': 1, 'image_id': 1, 'category_id': 1,
                                 'bbox': [0, 0, 8, 8], 'area': 64, 'iscrowd': 0,
                                 'parsing': 'person.png'}],
            }
            if parsing_names is not None:
                annotations['categories'][0]['parsing'] = parsing_names
            annotation_path = os.path.join(directory, 'annotations.json')
            with open(annotation_path, 'w') as handle:
                json.dump(annotations, handle)
            dataset = COCODataset(annotation_path, root, False, ('parsing',),
                                  Compose([RandomHorizontalFlip(1.0), ToTensor()]))
            loader = torch.utils.data.DataLoader(dataset, batch_size=1, num_workers=1,
                                                multiprocessing_context='spawn',
                                                collate_fn=BatchCollator())
            batches = list(loader)
            return batches[0][1][0].get_field('parsing').parsing

    def test_spawned_worker_flips_pixels_and_swaps_dataset_labels(self):
        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[:, :2] = 14
        parsing = self.load_flipped('CIHP', mask)
        expected = torch.zeros((1, 8, 8), dtype=torch.uint8)
        expected[:, :, -2:] = 15
        self.assertTrue(torch.equal(parsing, expected))

    def test_spawned_worker_uses_inclusivehuman_taxonomy_for_body_and_residual_labels(self):
        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[:4, :2] = 1
        mask[4:, :2] = 3
        names = ['_background_', 'left-upper-arm', 'right-upper-arm',
                 'left-calf-residual', 'right-calf-residual']
        parsing = self.load_flipped('InclusiveHuman-10K', mask, names)
        expected = torch.zeros((1, 8, 8), dtype=torch.uint8)
        expected[:, :4, -2:] = 2
        expected[:, 4:, -2:] = 4
        self.assertTrue(torch.equal(parsing, expected))


if __name__ == '__main__':
    unittest.main()
