from pathlib import Path
import shutil
import uuid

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
    conf: float = Form(0.45),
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
    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            detections.append({
                "class_id": cls_id,
                "class_name": result.names[cls_id],
                "confidence": float(box.conf[0]),
                "xyxy": [float(x) for x in box.xyxy[0].tolist()],
            })

    return {
        "image_id": image_id,
        "filename": file.filename,
        "confidence_threshold": conf,
        "num_detections": len(detections),
        "detections": detections,
        "output_dir": str(results[0].save_dir),
    }
