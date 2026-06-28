from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def train_yolo(args: argparse.Namespace) -> None:
    model_path = Path(args.model).resolve()
    data_path = Path(args.data).resolve()
    project_dir = Path(args.project).resolve()

    project_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path))

    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        patience=args.patience,
        save_period=args.save_period,
        imgsz=args.imgsz,
        batch=args.batch,
        cache=args.cache,
        workers=args.workers,
        amp=args.amp,
        cos_lr=args.cos_lr,
        optimizer=args.optimizer,
        close_mosaic=args.close_mosaic,
        seed=args.seed,
        device=args.device,
        project=str(project_dir),
        name=args.name,
        exist_ok=args.exist_ok,
    )

    print("Training completed.")
    print("Results:", results)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train YOLO11m for CariesWing-Detect."
    )

    parser.add_argument("--model", default="models/pretrained/yolo11m.pt")
    parser.add_argument("--data", default="data/processed/dataset_v001/dataset.yaml")
    parser.add_argument("--project", default="models/trained")
    parser.add_argument("--name", default="EXP-0002-yolo11m-v001")

    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--save-period", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=float, default=-1.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--optimizer", default="AdamW")
    parser.add_argument("--close-mosaic", type=int, default=25)

    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cos-lr", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exist-ok", action=argparse.BooleanOptionalAction, default=True)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    train_yolo(args)


if __name__ == "__main__":
    main()
