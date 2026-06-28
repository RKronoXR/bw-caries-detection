from __future__ import annotations

from pathlib import Path


DATASET_DIR = Path("data/processed/dataset_v001")
VALID_CLASSES = set(range(8))


def validate_split(split: str) -> None:
    image_dir = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split

    images = sorted(image_dir.glob("*.png"))
    labels = sorted(label_dir.glob("*.txt"))

    if len(images) != len(labels):
        raise RuntimeError(
            f"{split}: images={len(images)} labels={len(labels)}"
        )

    for image_path in images:
        label_path = label_dir / image_path.with_suffix(".txt").name

        if not label_path.exists():
            raise FileNotFoundError(f"Missing label: {label_path}")

        for line_number, line in enumerate(label_path.read_text().splitlines(), start=1):
            parts = line.split()

            if len(parts) != 5:
                raise RuntimeError(f"{label_path}:{line_number}: expected 5 values")

            class_id = int(parts[0])
            values = [float(x) for x in parts[1:]]

            if class_id not in VALID_CLASSES:
                raise RuntimeError(f"{label_path}:{line_number}: invalid class {class_id}")

            if not all(0 <= value <= 1 for value in values):
                raise RuntimeError(
                    f"{label_path}:{line_number}: YOLO coordinates outside [0, 1]"
                )

    print(f"{split}: OK | images={len(images)} labels={len(labels)}")


def main() -> None:
    for split in ["train", "val", "test"]:
        validate_split(split)

    if not (DATASET_DIR / "dataset.yaml").exists():
        raise FileNotFoundError("Missing dataset.yaml")

    print("YOLO dataset validation OK")


if __name__ == "__main__":
    main()
