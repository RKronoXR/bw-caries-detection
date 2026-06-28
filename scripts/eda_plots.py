from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    raw_dir = Path("data/raw/mendeley_caries_bitewings")
    output_dir = Path("outputs/reports/eda")
    output_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(raw_dir.rglob("*.json"))
    if len(json_files) != 1:
        raise FileNotFoundError(f"Expected 1 JSON file, found {len(json_files)}")

    data = json.loads(json_files[0].read_text())

    categories = {cat["id"]: cat["name"] for cat in data["categories"]}
    annotations = data["annotations"]

    class_counts = Counter(categories[ann["category_id"]] for ann in annotations)

    plt.figure(figsize=(8, 5))
    plt.bar(class_counts.keys(), class_counts.values())
    plt.title("Annotations per class")
    plt.xlabel("Class")
    plt.ylabel("Annotations")
    plt.tight_layout()
    plt.savefig(output_dir / "annotations_per_class.png", dpi=200)
    plt.close()

    annotations_per_image = defaultdict(int)
    bbox_widths = []
    bbox_heights = []

    for ann in annotations:
        annotations_per_image[ann["image_id"]] += 1
        _, _, width, height = ann["bbox"]
        bbox_widths.append(width)
        bbox_heights.append(height)

    plt.figure(figsize=(8, 5))
    plt.hist(list(annotations_per_image.values()), bins=20)
    plt.title("Annotations per image")
    plt.xlabel("Number of annotations")
    plt.ylabel("Images")
    plt.tight_layout()
    plt.savefig(output_dir / "annotations_per_image.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(bbox_widths, bbox_heights, alpha=0.5)
    plt.title("Bounding box width vs height")
    plt.xlabel("Width")
    plt.ylabel("Height")
    plt.tight_layout()
    plt.savefig(output_dir / "bbox_width_height.png", dpi=200)
    plt.close()

    print("EDA plots saved in:", output_dir)


if __name__ == "__main__":
    main()
