#!/usr/bin/env python3
"""Compute overall, common-class, and disability-class mIoU for IH-10K."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def rasterize(image, annotations):
    mask = np.zeros((image["height"], image["width"]), dtype=np.uint8)
    for annotation in annotations:
        category = int(annotation["category_id"])
        segmentation = annotation.get("segmentation", [])
        if segmentation and isinstance(segmentation[0], (int, float)):
            segmentation = [segmentation]
        for polygon in segmentation:
            points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
            cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], category)
    return mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, default=Path(
        "InclusiveHuman-10K/annotations/val.json"
    ))
    parser.add_argument("--images", type=Path, default=Path("InclusiveHuman-10K/images"))
    args = parser.parse_args()

    data = json.loads(args.annotations.read_text())
    names = {int(category["id"]): category["name"] for category in data["categories"]}
    images = {image["id"]: image for image in data["images"]}
    annotations = {}
    for annotation in data["annotations"]:
        if not annotation.get("ignore", 0) and not annotation.get("iscrowd", 0):
            annotations.setdefault(annotation["image_id"], []).append(annotation)

    histogram = np.zeros((len(names), len(names)), dtype=np.int64)
    evaluated = 0
    for image_id, image in images.items():
        prediction_path = args.predictions / Path(image["file_name"]).with_suffix(".png").name
        prediction = cv2.imread(str(prediction_path), cv2.IMREAD_GRAYSCALE)
        if prediction is None:
            continue
        ground_truth = rasterize(image, annotations.get(image_id, []))
        if prediction.shape != ground_truth.shape:
            raise SystemExit(
                f"Shape mismatch for {prediction_path.name}: "
                f"{prediction.shape} vs {ground_truth.shape}"
            )
        valid = (
            (ground_truth >= 0) & (ground_truth < len(names)) &
            (prediction >= 0) & (prediction < len(names))
        )
        histogram += np.bincount(
            len(names) * ground_truth[valid].astype(np.int64) + prediction[valid],
            minlength=len(names) ** 2,
        ).reshape(len(names), len(names))
        evaluated += 1

    if not evaluated:
        raise SystemExit(f"No matching prediction PNGs found in {args.predictions}")

    union = histogram.sum(1) + histogram.sum(0) - np.diag(histogram)
    iou = np.divide(
        np.diag(histogram), union,
        out=np.full(len(names), np.nan, dtype=np.float64),
        where=union != 0,
    )
    common = list(range(1, 28))
    disability = list(range(28, 62))

    def mean(indices):
        return float(np.nanmean(iou[indices]))

    print(f"images_evaluated: {evaluated}")
    print(f"overall_mIoU: {100 * mean(list(range(1, 62))):.2f}")
    print(f"common_mIoU: {100 * mean(common):.2f}")
    print(f"disability_related_mIoU: {100 * mean(disability):.2f}")
    print("disability_classes: " + ", ".join(names[index] for index in disability))


if __name__ == "__main__":
    main()
