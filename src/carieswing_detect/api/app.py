from pathlib import Path
import shutil
import uuid

import cv2
import numpy as np

from fastapi import FastAPI, File, UploadFile, Form
from ultralytics import YOLO

MODEL_PATH = Path("models/trained/EXP-0004-yolo11m-img1024-batch12-adamw/weights/best.pt")
UPLOAD_DIR = Path("outputs/api/uploads")
PRED_DIR = Path("outputs/api/predictions")

app = FastAPI(title="CariesWing-Detect API", version="0.1.0")
model = YOLO(str(MODEL_PATH))


@app.get("/")
def root():
    return {"project": "CariesWing-Detect", "status": "running"}


@app.post("/predict")
def predict(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    suffix = Path(file.filename).suffix or ".png"
    image_id = str(uuid.uuid4())
    input_path = UPLOAD_DIR / f"{image_id}{suffix}"

    with input_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    results = model.predict(
        source=str(input_path),
        conf=conf,
        imgsz=1024,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(PRED_DIR.resolve()),
        name=image_id,
        exist_ok=True,
    )

    detections = []
    save_dir = Path(results[0].save_dir)
    mask_dir = save_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    original = cv2.imread(str(input_path), cv2.IMREAD_GRAYSCALE)
    if original is None:
        raise ValueError(f"Could not read image: {input_path}")

    binary_mask = np.zeros_like(original, dtype=np.uint8)
    class_mask = np.zeros_like(original, dtype=np.uint8)

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = [int(round(x)) for x in box.xyxy[0].tolist()]

            x1 = max(0, min(x1, original.shape[1] - 1))
            x2 = max(0, min(x2, original.shape[1] - 1))
            y1 = max(0, min(y1, original.shape[0] - 1))
            y2 = max(0, min(y2, original.shape[0] - 1))

            binary_mask[y1:y2, x1:x2] = 255
            class_mask[y1:y2, x1:x2] = cls_id + 1

            detections.append({
                "class_id": cls_id,
                "class_name": result.names[cls_id],
                "confidence": float(box.conf[0]),
                "xyxy": [float(x) for x in box.xyxy[0].tolist()],
            })

    binary_mask_path = mask_dir / "binary_mask.png"
    class_mask_path = mask_dir / "class_mask.png"

    cv2.imwrite(str(binary_mask_path), binary_mask)
    cv2.imwrite(str(class_mask_path), class_mask)

    return {
        "image_id": image_id,
        "filename": file.filename,
        "confidence_threshold": conf,
        "num_detections": len(detections),
        "detections": detections,
        "output_dir": str(save_dir),
        "binary_mask_path": str(binary_mask_path),
        "class_mask_path": str(class_mask_path),
    }
