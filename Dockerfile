FROM nvcr.io/nvidia/pytorch:25.11-py3

WORKDIR /workspace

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
