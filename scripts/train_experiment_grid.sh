#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs/training

run_exp () {
  EXP_NAME="$1"
  MODEL="$2"
  IMGSZ="$3"
  BATCH="$4"
  OPTIMIZER="$5"
  LOG_FILE="logs/training/${EXP_NAME}.log"

  echo "Starting ${EXP_NAME}"
  echo "Log: ${LOG_FILE}"

  PYTHONUNBUFFERED=1 .venv/bin/python -u scripts/train_yolo.py \
    --model "${MODEL}" \
    --data data/processed/dataset_v001/dataset.yaml \
    --epochs 500 \
    --patience 50 \
    --save-period 10 \
    --imgsz "${IMGSZ}" \
    --batch "${BATCH}" \
    --workers 4 \
    --device 0 \
    --seed 42 \
    --optimizer "${OPTIMIZER}" \
    --close-mosaic 25 \
    --cache \
    --amp \
    --cos-lr \
    --project models/trained \
    --name "${EXP_NAME}" \
    --exist-ok \
    2>&1 | tee "${LOG_FILE}"
}

run_exp EXP-0003-yolo11m-img1024-batch8-adamw models/pretrained/yolo11m.pt 1024 8 AdamW
run_exp EXP-0004-yolo11m-img1024-batch12-adamw models/pretrained/yolo11m.pt 1024 12 AdamW
run_exp EXP-0005-yolo11m-img960-batch16-adamw models/pretrained/yolo11m.pt 960 16 AdamW

echo "All experiments completed."
