"""Report overall and taxonomy-grouped mIoU from parsing PNG predictions."""

import argparse
import json
import os

import cv2
import numpy as np


def _histogram(predictions, ground_truth, class_count):
    hist = np.zeros((class_count, class_count), dtype=np.int64)
    for name in sorted(os.listdir(predictions)):
        if not name.lower().endswith(".png"):
            continue
        pred_path = os.path.join(predictions, name)
        gt_path = os.path.join(ground_truth, name)
        if not os.path.isfile(gt_path):
            raise FileNotFoundError("Missing ground truth for {}".format(name))
        pred = cv2.imread(pred_path, cv2.IMREAD_UNCHANGED)
        gt = cv2.imread(gt_path, cv2.IMREAD_UNCHANGED)
        if pred is None or gt is None:
            raise ValueError("Could not read {}".format(name))
        if pred.shape != gt.shape:
            raise ValueError("{} has shape {} vs {}".format(name, pred.shape, gt.shape))
        valid = (gt >= 0) & (gt < class_count) & (pred >= 0) & (pred < class_count)
        hist += np.bincount(
            class_count * gt[valid].astype(np.int64) + pred[valid].astype(np.int64),
            minlength=class_count * class_count,
        ).reshape(class_count, class_count)
    return hist


def _miou(hist, ids):
    ids = np.asarray(ids, dtype=np.int64)
    diagonal = np.diag(hist)
    union = hist.sum(axis=1) + hist.sum(axis=0) - diagonal
    values = diagonal[ids] / union[ids]
    return float(np.nanmean(values)) if np.any(~np.isnan(values)) else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--annotation-file", required=True)
    parser.add_argument("--common-classes", nargs="+", required=True)
    parser.add_argument("--disability-classes", nargs="+", required=True)
    parser.add_argument(
        "--exclude-classes",
        nargs="*",
        default=[],
        help="Class names omitted from overall mIoU, e.g. background.",
    )
    args = parser.parse_args()

    with open(args.annotation_file, "r") as handle:
        categories = json.load(handle).get("categories", [])
    categories = sorted(categories, key=lambda item: item["id"])
    names = [item["name"] for item in categories]
    if not names or [item["id"] for item in categories] != list(range(1, len(names) + 1)):
        raise ValueError("categories must use contiguous COCO ids starting at 1")
    # Parsing PNGs in AIParsing use zero-based labels; COCO category ids are
    # one-based, so resolve names by their sorted category position.
    name_to_id = {name: index for index, name in enumerate(names)}

    def resolve(group, label):
        unknown = sorted(set(group) - set(name_to_id))
        if unknown:
            raise ValueError("Unknown {} class name(s): {}".format(label, ", ".join(unknown)))
        return [name_to_id[name] for name in group]

    common = resolve(args.common_classes, "common")
    disability = resolve(args.disability_classes, "disability")
    excluded = resolve(args.exclude_classes, "excluded") if args.exclude_classes else []
    hist = _histogram(args.predictions, args.ground_truth, len(names))
    overall_ids = [index for index in range(len(names)) if index not in excluded]
    print("overall_miou={:.4f}".format(_miou(hist, overall_ids)))
    print("disability_miou={:.4f}".format(_miou(hist, disability)))
    print("common_miou={:.4f}".format(_miou(hist, common)))


if __name__ == "__main__":
    main()
