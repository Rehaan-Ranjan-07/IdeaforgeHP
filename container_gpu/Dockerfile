# GPU server (x86_64, NVIDIA Blackwell sm_120, CUDA 12.8, cuDNN 9.10, TensorRT 10.9, Python 3.10).
# FROM the organisers' x86 twin base (docker load -i uav-geoloc-base_x86-twin.tar.gz); do not rebuild the base.
# Needs BuildKit. Build: docker build -t team5624-gpu:dev .
ARG BASE_IMAGE=uav-geoloc-base:x86-twin
FROM ${BASE_IMAGE}

# Pins match container_jetson/Dockerfile (same versions, cu128 wheels instead of Jetson cu126 wheels)
ARG TORCH_VERSION="2.8.0"
ARG TORCHVISION_VERSION="0.23.0"
ARG TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128"
ARG NUMPY_VERSION="1.26.4"
ARG OPENCV_VERSION="4.10.0.84"

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        libopenblas0 libgomp1 libjpeg-turbo8 libpng16-16 \
    && rm -rf /var/lib/apt/lists/*

# PyTorch GPU wheels (pypi.org's default x86 wheel is a different CUDA build; cu128 includes sm_120)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip3 install --index-url "${TORCH_INDEX_URL}" --extra-index-url https://pypi.org/simple \
        "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" "numpy==${NUMPY_VERSION}"

# Constrain torch/torchvision/numpy so later installs cannot replace the GPU build
RUN mkdir -p /opt/env && python3 -c "import importlib.metadata as m; \
print('\n'.join(f'{d}=={m.version(d)}' for d in ('torch','torchvision','numpy')))" > /opt/env/constraints.txt
ENV PIP_CONSTRAINT=/opt/env/constraints.txt

COPY requirements.txt /opt/env/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip3 install "opencv-contrib-python-headless==${OPENCV_VERSION}" -r /opt/env/requirements.txt

COPY gpu_check.py /opt/env/gpu_check.py
RUN python3 -c "import torch, torchvision, cv2, numpy; print('imports OK | torch', torch.__version__, '| cv2', cv2.__version__)"

# Offline at run time (--network none). Weights are read from the mounted /data/models.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/data/models/hf TORCH_HOME=/data/models/torch

# Environment only: code/ and models/ are mounted at /data/code and /data/models. No ENTRYPOINT; the harness starts /data/code/run serve.
