"""Convert InclusiveHuman-10k semantic COCO polygons to AIParsing format."""

import argparse
import json
import os
import shutil

import cv2
import numpy as np


def _draw_polygon(mask, polygon, value):
    points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    cv2.fillPoly(mask, [np.round(points).astype(np.int32)], int(value))


def convert_split(source_root, output_root, split):
    annotation_path = os.path.join(source_root, "annotations", split + ".json")
    with open(annotation_path, "r", encoding="utf-8") as handle:
        source = json.load(handle)

    categories = sorted(source["categories"], key=lambda item: item["id"])
    category_ids = [item["id"] for item in categories]
    if category_ids != list(range(len(categories))):
        raise ValueError("{} categories must be numbered 0..N-1".format(split))
    annotations_by_image = {}
    for annotation in source["annotations"]:
        annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)

    image_root = os.path.join(output_root, split + "_img")
    parsing_root = os.path.join(output_root, split + "_parsing")
    os.makedirs(image_root, exist_ok=True)
    os.makedirs(parsing_root, exist_ok=True)
    output_annotations = []

    for image in source["images"]:
        filename = image["file_name"]
        source_image = os.path.join(source_root, "images", filename)
        if not os.path.isfile(source_image):
            raise FileNotFoundError(source_image)
        shutil.copy2(source_image, os.path.join(image_root, filename))

        mask = np.zeros((image["height"], image["width"]), dtype=np.uint8)
        x0, y0 = image["width"], image["height"]
        x1 = y1 = 0
        for annotation in annotations_by_image.get(image["id"], []):
            category_id = int(annotation["category_id"])
            if category_id == 0:
                continue
            segmentation = annotation.get("segmentation", [])
            if isinstance(segmentation, list):
                for polygon in segmentation:
                    _draw_polygon(mask, polygon, category_id)
            x, y, width, height = annotation["bbox"]
            x0, y0 = min(x0, int(x)), min(y0, int(y))
            x1, y1 = max(x1, int(x + width)), max(y1, int(y + height))

        parsing_name = os.path.splitext(filename)[0] + ".png"
        cv2.imwrite(os.path.join(parsing_root, parsing_name), mask)
        if x1 <= x0 or y1 <= y0:
            x0, y0, x1, y1 = 0, 0, image["width"], image["height"]
        output_annotations.append({
            "id": image["id"],
            "image_id": image["id"],
            "category_id": 1,
            "bbox": [x0, y0, x1 - x0, y1 - y0],
            "area": int(np.count_nonzero(mask)),
            "iscrowd": 0,
            "parsing": parsing_name,
        })

    annotation_root = os.path.join(output_root, "annotations")
    os.makedirs(annotation_root, exist_ok=True)
    output = {
        "images": source["images"],
        "annotations": output_annotations,
        "categories": [{
            "id": 1,
            "name": "person",
            "supercategory": "person",
            "parsing": ["_background_"] + [item["name"] for item in categories[1:]],
        }],
    }
    with open(os.path.join(annotation_root, split + ".json"), "w",
              encoding="utf-8") as handle:
        json.dump(output, handle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    for split in ("train", "val", "test"):
        convert_split(args.source_root, args.output_root, split)


if __name__ == "__main__":
    main()
