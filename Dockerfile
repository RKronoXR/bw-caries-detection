FROM nvcr.io/nvidia/pytorch:25.11-py3

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    libxcb1 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    ultralytics \
    opencv-python-headless \
    fastapi \
    uvicorn \
    streamlit \
    python-multipart \
    albumentations \
    pydantic \
    scikit-learn \
    ipykernel

COPY . /workspace

ENV PYTHONPATH=/workspace/src
