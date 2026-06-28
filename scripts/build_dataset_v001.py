from __future__ import annotations

import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import yaml


RAW_DIR = Path("data/raw/mendeley_caries_bitewings")
OUT_DIR = Path("data/processed/dataset_v001")
SEED = 42

CLASS_MAP = {
    1: 0,  # E0
    2: 1,  # E1
    3: 2,  # E2
    4: 3,  # E3
    5: 4,  # E4
    6: 5,  # N1
    7: 6,  # N2
    8: 7,  # N3
}

NAMES = ["E0", "E1", "E2", "E3", "E4", "N1", "N2", "N3"]


def coco_bbox_to_yolo(bbox: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    x, y, w, h = bbox
    x_center = (x + w / 2) / width
    y_center = (y + h / 2) / height
    return x_center, y_center, w / width, h / height


def main() -> None:
    json_files = sorted(RAW_DIR.rglob("*.json"))
    if len(json_files) != 1:
        raise RuntimeError(f"Expected 1 JSON file, found {len(json_files)}")

    coco = json.loads(json_files[0].read_text())

    image_by_id = {img["id"]: img for img in coco["images"]}
    anns_by_image = defaultdict(list)

    for ann in coco["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)

    image_ids = list(image_by_id.keys())
    random.Random(SEED).shuffle(image_ids)

    n = len(image_ids)
    train_ids = set(image_ids[: int(n * 0.70)])
    val_ids = set(image_ids[int(n * 0.70): int(n * 0.85)])
    test_ids = set(image_ids[int(n * 0.85):])

    splits = {
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
    }

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    for split in splits:
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    image_paths = {p.name: p for p in RAW_DIR.rglob("*.png")}

    for split, ids in splits.items():
        for image_id in ids:
            img = image_by_id[image_id]
            file_name = img["file_name"]
            width = img["width"]
            height = img["height"]

            src_img = image_paths[file_name]
            dst_img = OUT_DIR / "images" / split / file_name
            shutil.copy2(src_img, dst_img)

            lines = []
            for ann in anns_by_image[image_id]:
                class_id = CLASS_MAP[ann["category_id"]]
                x, y, w, h = coco_bbox_to_yolo(ann["bbox"], width, height)
                lines.append(f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")

            label_path = OUT_DIR / "labels" / split / file_name.replace(".png", ".txt")
            label_path.write_text("\n".join(lines) + "\n")

    dataset_yaml = {
        "path": str(OUT_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(NAMES)},
    }

    (OUT_DIR / "dataset.yaml").write_text(yaml.safe_dump(dataset_yaml, sort_keys=False))

    print("Dataset built:", OUT_DIR)
    print("Train:", len(train_ids))
    print("Val:", len(val_ids))
    print("Test:", len(test_ids))


if __name__ == "__main__":
    main()
