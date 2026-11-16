import cv2
import numpy as np

from torch import nn
from torch.nn import functional as F

from maskrcnn_benchmark.structures.bounding_box import BoxList
from models.ops.misc import interpolate
from maskrcnn_benchmark.config import cfg


# TODO check if want to return a single BoxList or a composite
# object
class ParsingPostProcessor(nn.Module):
    """
    From the results of the CNN, post process the masks
    by taking the mask corresponding to the class with max
    probability (which are of fixed size and directly output
    by the CNN) and return the masks in the mask field of the BoxList.
    If a masker object is passed, it will additionally
    project the masks in the image according to the locations in boxes,
    """

    def __init__(self):
        super(ParsingPostProcessor, self).__init__()

    def forward(self, x, boxes):
        """
        Arguments:
            x (Tensor): the mask logits
            boxes (list[BoxList]): bounding boxes that are used as
                reference, one for ech image
        Returns:
            results (list[BoxList]): one BoxList for each image, containing
                the extra field mask
        """
        parsing_prob = x
        parsing_prob = F.softmax(parsing_prob, dim=1)

        boxes_per_image = [len(box) for box in boxes]
        parsing_prob = parsing_prob.split(boxes_per_image, dim=0)

        results = []
        for prob, box in zip(parsing_prob, boxes):
            bbox = BoxList(box.bbox, box.size, mode="xyxy")

            for field in box.fields():
                bbox.add_field(field, box.get_field(field))
            bbox_scores = bbox.get_field("scores")
            bbox.add_field("parsing", prob)#prob.cpu().numpy())
            bbox.add_field("parsing_scores", bbox_scores.cpu().numpy())
            results.append(bbox)

        return results


def expand_boxes(boxes, h, w):
    """Expand an array of boxes by a given scale."""
    w_half = (boxes[:, 2] - boxes[:, 0]) * .5
    h_half = (boxes[:, 3] - boxes[:, 1]) * .5
    x_c = (boxes[:, 2] + boxes[:, 0]) * .5
    y_c = (boxes[:, 3] + boxes[:, 1]) * .5

    h_scale = (h + 2.0) / h
    w_scale = (w + 2.0) / w
    w_half *= w_scale
    h_half *= h_scale

    boxes_exp = np.zeros(boxes.shape)
    boxes_exp[:, 0] = x_c - w_half
    boxes_exp[:, 2] = x_c + w_half
    boxes_exp[:, 1] = y_c - h_half
    boxes_exp[:, 3] = y_c + h_half

    return boxes_exp


def _resize_parsing_labels(parsing, size, fuse=None):
    """Resize scores and compute argmax without a resized H x W x C array."""
    channels, height, width = parsing.shape
    padded = np.zeros((height + 2, width + 2), dtype=np.float32)
    labels = np.zeros((size[1], size[0]), dtype=np.uint8)
    best = None
    for channel in range(channels):
        padded[1:-1, 1:-1] = parsing[channel]
        scores = cv2.resize(padded, size, interpolation=cv2.INTER_LINEAR)
        if fuse is not None:
            fuse(scores, channel)
        if best is None:
            best = scores
        else:
            higher = scores > best
            np.copyto(best, scores, where=higher)
            labels[higher] = channel
            del higher
        del scores
    return labels


def iter_parsing_results(parsings, boxes, semseg=None):
    """Yield one full-image label mask at a time, using only 2-D work arrays."""
    im_w, im_h = boxes.size
    height, width = parsings.shape[2:]
    expanded = expand_boxes(boxes.bbox.numpy(), height, width).astype(np.int32)
    for parsing, box in zip(parsings, expanded):
        w, h = max(int(box[2] - box[0] + 1), 1), max(int(box[3] - box[1] + 1), 1)
        x0, x1 = max(int(box[0]), 0), min(int(box[2]) + 1, im_w)
        y0, y1 = max(int(box[1]), 0), min(int(box[3]) + 1, im_h)
        result = np.zeros((im_h, im_w), dtype=np.uint8)
        if x1 > x0 and y1 > y0:
            crop = (slice(y0 - box[1], y1 - box[1]), slice(x0 - box[0], x1 - box[0]))
            labels = _resize_parsing_labels(parsing, (w, h))
            if semseg is not None:
                foreground = labels[crop] > 0

                def fuse(scores, channel):
                    semantic_scores = cv2.resize(semseg[:, :, channel], (im_w, im_h),
                                                 interpolation=cv2.INTER_LINEAR)
                    scores[crop] += semantic_scores[y0:y1, x0:x1] * foreground * cfg.AIParsing.SEMSEG_FUSE_WEIGHT

                del labels
                labels = _resize_parsing_labels(parsing, (w, h), fuse)
            result[y0:y1, x0:x1] = labels[crop]
            del labels
        yield result


def parsing_results(parsings, boxes, semseg=None):
    # Preserve the list-returning interface used by the existing inference tools.
    return list(iter_parsing_results(parsings, boxes, semseg))


def parsing_post_processor():
    parsing_post_processor = ParsingPostProcessor()
    return parsing_post_processor
