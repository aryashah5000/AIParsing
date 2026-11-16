import os
import tempfile
import unittest

import cv2
import numpy as np
import torch

from maskrcnn_benchmark.config import cfg
from maskrcnn_benchmark.engine.validation import validation_miou
from maskrcnn_benchmark.engine.trainer import do_train
from maskrcnn_benchmark.structures.bounding_box import BoxList
from maskrcnn_benchmark.utils.checkpoint import Checkpointer


class Dataset(object):
    def __init__(self, root):
        self.root = root

    def __len__(self):
        return 1

    def get_img_info(self, index):
        return dict(file_name='person.jpg', width=2, height=2)


class Loader(object):
    def __init__(self, root, count=1):
        self.dataset = Dataset(root)
        self.count = count

    def __len__(self):
        return self.count

    def __iter__(self):
        for _ in range(self.count):
            yield torch.zeros(1), [], [0]


class MissedPersonModel(torch.nn.Module):
    def forward(self, images):
        # GeneralizedRCNN drops empty proposals and returns [] for a missed image.
        return []


class TrainingModel(MissedPersonModel):
    def __init__(self):
        super(TrainingModel, self).__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))

    def forward(self, images, targets=None):
        if self.training:
            return {'loss_parsing': self.weight ** 2}
        return super(TrainingModel, self).forward(images)


def validation_fixture(directory, mask=None, mask_directory='val_seg'):
    root = os.path.join(directory, 'val_img')
    os.makedirs(root)
    os.makedirs(os.path.join(directory, mask_directory))
    if mask is None:
        mask = np.array([[0, 0], [1, 1]], dtype=np.uint8)
    cv2.imwrite(os.path.join(directory, mask_directory, 'person.png'), mask)
    return root


class DetectedPersonModel(torch.nn.Module):
    def forward(self, images):
        result = BoxList(torch.tensor([[0., 0., 1., 1.]]), (2, 2))
        probabilities = torch.zeros((1, 2, 4, 4))
        probabilities[:, 1] = 1
        result.add_field('parsing', probabilities)
        result.add_field('parsing_scores', np.array([0.9]))
        return [result]


class InvalidTrainingModel(TrainingModel):
    def __init__(self, invalid_gradient):
        super(InvalidTrainingModel, self).__init__()
        self.invalid_gradient = invalid_gradient

    def forward(self, images, targets=None):
        if self.invalid_gradient:
            # Finite loss of zero, but the derivative is infinite at weight=1.
            return {'loss_parsing': torch.sqrt(self.weight - 1)}
        return {'loss_parsing': self.weight * float('nan')}


class ValidationTests(unittest.TestCase):
    def test_large_mask_histogram_includes_all_rows_and_ignores_void_pixels(self):
        class TallDataset(Dataset):
            def get_img_info(self, index):
                return dict(file_name='person.jpg', width=2, height=600)

        with tempfile.TemporaryDirectory() as directory:
            mask = np.zeros((600, 2), dtype=np.uint8)
            mask[200:400] = 1
            mask[400:] = 255
            root = validation_fixture(directory, mask)
            loader = Loader(root)
            loader.dataset = TallDataset(root)
            config = cfg.clone()
            config.AIParsing.NUM_PARSING = 2
            self.assertAlmostEqual(validation_miou(config, MissedPersonModel(), loader, 'cpu'), 0.25)

    def test_validation_failure_preserves_the_completed_training_update(self):
        with tempfile.TemporaryDirectory() as directory:
            config = cfg.clone()
            config.SOLVER.EARLY_STOPPING.ENABLED = True
            model = TrainingModel()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 100)
            checkpointer = Checkpointer(model, optimizer, scheduler, directory, True)
            with self.assertRaisesRegex(RuntimeError, 'Parsing validation failed'):
                do_train(config, model, Loader(directory, 2), Loader(directory + '_img'),
                         optimizer, scheduler, checkpointer, 'cpu', 10, 1, {'iteration': 0})
            saved = torch.load(os.path.join(directory, 'model_0000001.pth'))
            self.assertEqual(saved['iteration'], 1)
            self.assertAlmostEqual(saved['model']['weight'].item(), 0.98, places=5)

    def test_rejected_detection_does_not_change_the_background_prediction(self):
        class LowScoreModel(DetectedPersonModel):
            def forward(self, images):
                result = super(LowScoreModel, self).forward(images)
                result[0].add_field('parsing_scores', np.array([0.1]))
                return result

        with tempfile.TemporaryDirectory() as directory:
            root = validation_fixture(directory)
            config = cfg.clone()
            config.AIParsing.NUM_PARSING = 2
            self.assertAlmostEqual(validation_miou(config, LowScoreModel(), Loader(root), 'cpu'), 0.25)

    def test_converted_dataset_can_select_its_full_image_parsing_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = validation_fixture(directory, mask_directory='val_parsing')
            config = cfg.clone()
            config.AIParsing.NUM_PARSING = 2
            config.SOLVER.EARLY_STOPPING.GROUND_TRUTH_DIRECTORY = 'val_parsing'
            self.assertAlmostEqual(validation_miou(config, MissedPersonModel(), Loader(root), 'cpu'), 0.25)

    def test_invalid_losses_or_gradients_cannot_update_weights_or_save_checkpoints(self):
        for invalid_gradient in (False, True):
            with self.subTest(invalid_gradient=invalid_gradient), tempfile.TemporaryDirectory() as directory:
                config = cfg.clone()
                model = InvalidTrainingModel(invalid_gradient)
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 100)
                checkpointer = Checkpointer(model, optimizer, scheduler, directory, True)
                expected = 'gradients' if invalid_gradient else 'loss'
                with self.assertRaisesRegex(RuntimeError, 'Non-finite ' + expected):
                    do_train(config, model, Loader(directory, 1), None, optimizer,
                             scheduler, checkpointer, 'cpu', 1, 0, {'iteration': 0})
                self.assertEqual(model.weight.item(), 1.0)
                self.assertEqual(os.listdir(directory), [])

    def test_detected_person_is_projected_to_full_image(self):
        with tempfile.TemporaryDirectory() as directory:
            root = validation_fixture(directory, np.ones((2, 2), dtype=np.uint8))
            config = cfg.clone()
            config.AIParsing.NUM_PARSING = 2
            self.assertAlmostEqual(validation_miou(config, DetectedPersonModel(), Loader(root), 'cpu'), 1.0)

    def test_validation_rejects_missing_masks_and_restores_eval_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            model = MissedPersonModel().eval()
            with self.assertRaises(ValueError):
                validation_miou(cfg, model, Loader(os.path.join(directory, 'val_img')), 'cpu')
            self.assertFalse(model.training)

    def test_incomplete_validation_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                validation_miou(cfg, MissedPersonModel(), Loader(directory + '_img', 0), 'cpu')

    def test_training_saves_best_and_stops_with_resumable_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = validation_fixture(directory)
            config = cfg.clone()
            config.AIParsing.NUM_PARSING = 2
            config.SOLVER.EARLY_STOPPING.ENABLED = True
            config.SOLVER.EARLY_STOPPING.PATIENCE = 2
            config.SOLVER.EARLY_STOPPING.MIN_ITERATIONS = 0
            config.SOLVER.MAX_ITER = 10
            model = TrainingModel()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 100)
            checkpointer = Checkpointer(model, optimizer, scheduler, directory, True)
            arguments = {'iteration': 0}
            do_train(config, model, Loader(root, 10), Loader(root), optimizer,
                     scheduler, checkpointer, 'cpu', 2, 2, arguments)
            best = torch.load(os.path.join(directory, 'model_best.pth'))
            final = torch.load(os.path.join(directory, 'model_final.pth'))
            self.assertEqual(best['iteration'], 2)
            self.assertEqual(final['iteration'], 6)
            self.assertEqual(final['early_stopping']['bad_evaluations'], 2)
            self.assertAlmostEqual(final['early_stopping']['best_score'], 0.25)
            self.assertEqual(checkpointer.load()['iteration'], 6)
            # Resuming an already stopped run must not take another optimizer step.
            resumed = checkpointer.load()
            do_train(config, model, Loader(root, 4), Loader(root), optimizer,
                     scheduler, checkpointer, 'cpu', 2, 2, resumed)
            self.assertEqual(resumed['iteration'], 6)

    def test_missed_detections_count_and_model_mode_is_restored(self):
        with tempfile.TemporaryDirectory() as directory:
            root = validation_fixture(directory)
            config = cfg.clone()
            config.AIParsing.NUM_PARSING = 2
            model = MissedPersonModel()
            model.train()
            self.assertAlmostEqual(validation_miou(config, model, Loader(root), 'cpu'), 0.25)
            self.assertTrue(model.training)


if __name__ == '__main__':
    unittest.main()
