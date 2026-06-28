#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs/training

run_exp () {
  EXP_NAME="$1"
  MODEL="$2"
  IMGSZ="$3"
  BATCH="$4"
  OPTIMIZER="$5"
  LR0="$6"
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
    --workers 8 \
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

run_exp EXP-0003-yolo11m-img1280 models/pretrained/yolo11m.pt 1280 -1 AdamW 0.001
run_exp EXP-0004-yolo11m-img1024-batch8 models/pretrained/yolo11m.pt 1024 8 AdamW 0.001
run_exp EXP-0005-yolo11m-img1280-batch8 models/pretrained/yolo11m.pt 1280 8 AdamW 0.001

echo "All experiments completed."
