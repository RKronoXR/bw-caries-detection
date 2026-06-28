#!/usr/bin/env bash
set -euo pipefail

cd /home/rkronoxr/Workspace/ACTA-AI-Lab/bw-caries-detection

mkdir -p logs/app

echo "Starting FastAPI on http://127.0.0.1:8000"
.venv/bin/python scripts/run_api.py > logs/app/api.log 2>&1 &
API_PID=$!

sleep 5

echo "Starting Streamlit on http://127.0.0.1:8501"
.venv/bin/python scripts/run_streamlit.py > logs/app/streamlit.log 2>&1 &
STREAMLIT_PID=$!

echo "$API_PID" > logs/app/api.pid
echo "$STREAMLIT_PID" > logs/app/streamlit.pid

echo "App started."
echo "FastAPI PID: $API_PID"
echo "Streamlit PID: $STREAMLIT_PID"
echo "Open: http://127.0.0.1:8501"

wait
