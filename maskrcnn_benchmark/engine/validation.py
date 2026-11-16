"""Full-image parsing mIoU for checkpoint selection, without prediction files."""

import os

import cv2
import numpy as np
import torch

from maskrcnn_benchmark.modeling.roi_heads.parsing_head.inference import iter_parsing_results


def validation_miou(cfg, model, data_loader, device, histogram_path=None):
    """Score every image once; include background and ignore absent classes.

    Uses the same projection, score threshold and overlap order as parsing_png.
    The caller supplies a complete, non-distributed validation loader.
    """
    dataset = data_loader.dataset
    root = os.path.normpath(dataset.root)
    if not root.endswith('_img'):
        raise ValueError('Parsing validation requires an image directory ending in _img')
    ground_truth_dir = root[:-4] + '_seg'
    configured_directory = cfg.SOLVER.EARLY_STOPPING.GROUND_TRUTH_DIRECTORY
    if configured_directory:
        ground_truth_dir = os.path.join(os.path.dirname(root), configured_directory)
    class_count = cfg.AIParsing.NUM_PARSING
    histogram = np.zeros((class_count, class_count), dtype=np.int64)
    seen = set()
    training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for images, _, image_ids in data_loader:
                if len(image_ids) != 1:
                    raise ValueError('Parsing validation requires one image per batch')
                outputs = model(images.to(device))
                # The detector drops images with no proposals. With a single
                # image there is no ambiguity about which image was missed.
                if len(outputs) == 0:
                    outputs = [None]
                if len(outputs) != len(image_ids):
                    raise ValueError('Validation output count does not match image count')
                for output, image_id in zip(outputs, image_ids):
                    if image_id in seen:
                        raise ValueError('Validation loader repeated an image')
                    seen.add(image_id)
                    info = dataset.get_img_info(image_id)
                    prediction = np.zeros((info['height'], info['width']), dtype=np.uint8)
                    if output is not None and len(output):
                        output = output.to('cpu').resize((info['width'], info['height']))
                        scores = np.asarray(output.get_field('parsing_scores'))
                        order = scores.argsort()
                        selected = order[scores[order] >= cfg.AIParsing.SEMSEG_SCORE_THRESH]
                        # Projection allocates full-image arrays per region.
                        # Rejected regions cannot affect the merged prediction.
                        if selected.size:
                            output = output[selected]
                            probabilities = output.get_field('parsing')
                            if torch.is_tensor(probabilities):
                                probabilities = probabilities.numpy()
                            for part in iter_parsing_results(probabilities, output):
                                np.copyto(prediction, part, where=part > 0)
                    name = os.path.splitext(info['file_name'])[0] + '.png'
                    path = os.path.join(ground_truth_dir, name)
                    target = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                    if target is None:
                        raise ValueError('Could not read validation mask: ' + path)
                    if target.shape != prediction.shape:
                        raise ValueError('Validation mask shape mismatch: ' + path)
                    # Keep temporary int64 arrays bounded even for camera-sized
                    # originals; histogram counts are identical across blocks.
                    for row in range(0, target.shape[0], 256):
                        target_rows = target[row:row + 256]
                        predicted_rows = prediction[row:row + 256]
                        valid = (target_rows >= 0) & (target_rows < class_count)
                        histogram += np.bincount(
                            class_count * target_rows[valid].astype(np.int64) + predicted_rows[valid],
                            minlength=class_count ** 2,
                        ).reshape(class_count, class_count)
    finally:
        model.train(training)
    if len(seen) != len(dataset) or not seen:
        raise ValueError('Validation must cover the entire nonempty dataset')
    diagonal = np.diag(histogram)
    union = histogram.sum(axis=0) + histogram.sum(axis=1) - diagonal
    present = union > 0
    if not np.any(present):
        raise ValueError('Validation masks contain no valid pixels')
    if histogram_path is not None:
        np.save(histogram_path, histogram)
    return float(np.mean(diagonal[present] / union[present]))
