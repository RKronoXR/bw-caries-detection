FROM ultralytics/ultralytics:latest

WORKDIR /workspace

COPY requirements-docker.txt /workspace/requirements-docker.txt

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-docker.txt

COPY . /workspace

ENV PYTHONPATH=/workspace/src
