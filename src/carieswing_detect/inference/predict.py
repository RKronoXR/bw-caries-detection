from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO inference on bitewing images.")
    parser.add_argument("--model", default="models/trained/EXP-0004-yolo11m-img1024-batch12-adamw/weights/best.pt")
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", default="outputs/predictions")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=1024)
    args = parser.parse_args()

    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    results = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(output_dir),
        name="predict",
        exist_ok=True,
    )

    json_rows = []
    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            json_rows.append({
                "image": Path(result.path).name,
                "class_id": cls_id,
                "class_name": result.names[cls_id],
                "confidence": float(box.conf[0]),
                "xyxy": [float(x) for x in box.xyxy[0].tolist()],
            })

    json_path = Path(results[0].save_dir) / "predictions.json"
    json_path.write_text(json.dumps(json_rows, indent=2))

    print("Predictions saved in:", output_dir / "predict")
    print("JSON saved:", json_path)


if __name__ == "__main__":
    main()
