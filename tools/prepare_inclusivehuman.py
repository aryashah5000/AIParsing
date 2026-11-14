#!/usr/bin/env python3
"""Prepare InclusiveHuman-10K COCO polygons for the repository's parsing loader."""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np


def polygon_points(segmentation):
    if not isinstance(segmentation, list):
        return []
    if segmentation and isinstance(segmentation[0], (int, float)):
        segmentation = [segmentation]
    return [
        np.asarray(points, dtype=np.float32).reshape(-1, 2)
        for points in segmentation
        if len(points) >= 6
    ]


def prepare_split(source, destination, split):
    source = Path(source)
    destination = Path(destination)
    annotation_path = source / "annotations" / f"{split}.json"
    data = json.loads(annotation_path.read_text())
    image_by_id = {image["id"]: image for image in data["images"]}
    anns_by_image = {}
    for annotation in data["annotations"]:
        if not annotation.get("ignore", 0) and not annotation.get("iscrowd", 0):
            anns_by_image.setdefault(annotation["image_id"], []).append(annotation)

    image_dir = destination / f"{split}_img"
    parsing_dir = destination / f"{split}_parsing"
    image_dir.mkdir(parents=True, exist_ok=True)
    parsing_dir.mkdir(parents=True, exist_ok=True)

    output_annotations = []
    annotation_id = 1
    for image_id, image in image_by_id.items():
        width, height = image["width"], image["height"]
        grouped = {}
        for annotation in anns_by_image.get(image_id, []):
            grouped.setdefault(annotation.get("track_id", annotation["id"]), []).append(annotation)

        for track_id, regions in grouped.items():
            parsing = np.zeros((height, width), dtype=np.uint8)
            x1, y1 = width, height
            x2, y2 = 0, 0
            for region in regions:
                category_id = int(region["category_id"])
                for points in polygon_points(region["segmentation"]):
                    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
                    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
                    cv2.fillPoly(parsing, [np.rint(points).astype(np.int32)], category_id)
                bx, by, bw, bh = region["bbox"]
                x1 = min(x1, bx)
                y1 = min(y1, by)
                x2 = max(x2, bx + bw)
                y2 = max(y2, by + bh)

            if not np.any(parsing):
                continue
            parsing_name = f"{image_id:06d}-{track_id}.png"
            cv2.imwrite(str(parsing_dir / parsing_name), parsing)
            output_annotations.append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "parsing": parsing_name,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": float(np.count_nonzero(parsing)),
                    "segmentation": [],
                    "iscrowd": 0,
                }
            )
            annotation_id += 1

        image_link = image_dir / image["file_name"]
        if not image_link.exists():
            image_link.symlink_to((source / "images" / image["file_name"]).resolve())

    parsing_names = ["_background_"] + [
        category["name"] for category in data["categories"] if category["id"] != 0
    ]
    output = {
        "info": data.get("info", {}),
        "images": list(data["images"]),
        "annotations": output_annotations,
        "categories": [{"id": 1, "name": "person", "parsing": parsing_names}],
    }
    annotation_dir = destination / "annotations"
    annotation_dir.mkdir(exist_ok=True)
    (annotation_dir / f"IH10K_{split}.json").write_text(json.dumps(output))
    print(f"{split}: {len(data['images'])} images, {len(output_annotations)} instances")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--destination", type=Path, default=Path("datasets/InclusiveHuman-10K"))
    args = parser.parse_args()
    for split in ("train", "val", "test"):
        prepare_split(args.source, args.destination, split)


if __name__ == "__main__":
    main()
