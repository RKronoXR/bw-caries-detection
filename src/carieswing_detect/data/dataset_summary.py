from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


def find_annotation_file(raw_dir: Path) -> Path:
    json_files = sorted(raw_dir.rglob("*.json"))
    if len(json_files) != 1:
        raise FileNotFoundError(
            f"Expected exactly 1 JSON annotation file, found {len(json_files)}"
        )
    return json_files[0]


def summarize_dataset(raw_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    annotation_file = find_annotation_file(raw_dir)
    data = json.loads(annotation_file.read_text())

    images = data["images"]
    annotations = data["annotations"]
    categories = {cat["id"]: cat["name"] for cat in data["categories"]}

    image_files = sorted(raw_dir.rglob("*.png"))
    image_names = {path.name for path in image_files}

    missing_images = [
        image["file_name"]
        for image in images
        if image["file_name"] not in image_names
    ]

    annotations_per_category = Counter(
        categories[ann["category_id"]] for ann in annotations
    )

    annotations_per_image = defaultdict(int)
    bbox_widths = []
    bbox_heights = []
    bbox_areas = []

    for ann in annotations:
        annotations_per_image[ann["image_id"]] += 1
        _, _, width, height = ann["bbox"]
        bbox_widths.append(width)
        bbox_heights.append(height)
        bbox_areas.append(width * height)

    summary = {
        "annotation_file": str(annotation_file),
        "num_local_png_images": len(image_files),
        "num_images_in_json": len(images),
        "num_annotations": len(annotations),
        "categories": categories,
        "annotations_per_category": dict(annotations_per_category),
        "missing_images": missing_images,
        "min_annotations_per_image": min(annotations_per_image.values()),
        "max_annotations_per_image": max(annotations_per_image.values()),
        "mean_annotations_per_image": sum(annotations_per_image.values())
        / len(images),
        "bbox_width_min": min(bbox_widths),
        "bbox_width_max": max(bbox_widths),
        "bbox_height_min": min(bbox_heights),
        "bbox_height_max": max(bbox_heights),
        "bbox_area_min": min(bbox_areas),
        "bbox_area_max": max(bbox_areas),
    }

    output_file = output_dir / "dataset_summary.json"
    output_file.write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))


def main() -> None:
    summarize_dataset(
        raw_dir=Path("data/raw/mendeley_caries_bitewings"),
        output_dir=Path("outputs/reports"),
    )


if __name__ == "__main__":
    main()
