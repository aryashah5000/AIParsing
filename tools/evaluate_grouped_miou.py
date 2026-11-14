#!/usr/bin/env python3
"""Report overall and taxonomy-defined grouped parsing mIoU."""

import argparse
import json
import os

import cv2
import numpy as np


def fast_hist(label, prediction, count):
    valid = (label >= 0) & (label < count)
    return np.bincount(
        count * label[valid].astype(int) + prediction[valid],
        minlength=count * count,
    ).reshape(count, count)


def class_names(annotation_file):
    with open(annotation_file) as stream:
        data = json.load(stream)
    return data["categories"][0]["parsing"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, help="Directory of predicted PNGs")
    parser.add_argument("--ground-truth", required=True, help="Directory of GT parsing PNGs")
    parser.add_argument("--annotation-file", required=True)
    parser.add_argument("--common-classes", nargs="+", required=True)
    parser.add_argument("--disability-classes", nargs="+", required=True)
    args = parser.parse_args()

    names = class_names(args.annotation_file)
    indices = {name.lower(): index for index, name in enumerate(names)}

    def resolve(group):
        missing = [name for name in group if name.lower() not in indices]
        if missing:
            raise SystemExit(
                "Classes not present in annotation taxonomy: {}. Available classes: {}".format(
                    ", ".join(missing), ", ".join(names)
                )
            )
        return [indices[name.lower()] for name in group]

    common = resolve(args.common_classes)
    disability = resolve(args.disability_classes)
    histogram = np.zeros((len(names), len(names)), dtype=np.int64)
    prediction_files = sorted(
        file_name
        for file_name in os.listdir(args.predictions)
        if file_name.lower().endswith(".png")
    )
    if not prediction_files:
        raise SystemExit("No PNG predictions found in {}".format(args.predictions))

    for file_name in prediction_files:
        prediction_path = os.path.join(args.predictions, file_name)
        ground_truth_path = os.path.join(args.ground_truth, file_name)
        if not os.path.exists(ground_truth_path):
            raise SystemExit("Missing ground truth for {}".format(file_name))
        prediction = cv2.imread(prediction_path, cv2.IMREAD_GRAYSCALE)
        ground_truth = cv2.imread(ground_truth_path, cv2.IMREAD_GRAYSCALE)
        if prediction is None or ground_truth is None:
            raise SystemExit("Could not read {}".format(file_name))
        if prediction.shape != ground_truth.shape:
            raise SystemExit("Shape mismatch for {}".format(file_name))
        histogram += fast_hist(ground_truth.ravel(), prediction.ravel(), len(names))

    union = histogram.sum(axis=1) + histogram.sum(axis=0) - np.diag(histogram)
    iou = np.divide(
        np.diag(histogram),
        union,
        out=np.full(len(names), np.nan, dtype=float),
        where=union != 0,
    )

    def group_miou(group):
        values = iou[group]
        if np.all(np.isnan(values)):
            raise SystemExit("No ground-truth pixels found for requested class group")
        return float(np.nanmean(values))

    print("overall_mIoU: {:.2f}".format(100 * np.nanmean(iou)))
    print("disability_related_mIoU: {:.2f}".format(100 * group_miou(disability)))
    print("common_mIoU: {:.2f}".format(100 * group_miou(common)))


if __name__ == "__main__":
    main()
