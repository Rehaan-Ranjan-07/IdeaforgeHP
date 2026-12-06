# GPU server (x86_64, NVIDIA Blackwell sm_120, CUDA 12.8, cuDNN 9.10, TensorRT 10.9, Python 3.10).
# FROM the organisers' x86 twin base (docker load -i uav-geoloc-base_x86-twin.tar.gz); do not rebuild the base.
# Needs BuildKit. Build: docker build --platform linux/amd64 -t team5624-gpu:<tag> .
# Check: python3 <kit>/tools/freeze.py --check-base team5624-gpu:<tag>   (BASE OK = built FROM the published x86 twin,
# base/published_x86.json; freeze.py --image-x86 refuses anything else). Steps: README.md, ../container_jetson/SUBMISSION_CHECKLIST.md.
ARG BASE_IMAGE=uav-geoloc-base:x86-twin
FROM ${BASE_IMAGE}

# Pins match the end-term kit's base/versions.env (TORCH_WHL_X86, TORCHVISION_WHL_X86) and starter/Dockerfile, and
# container_jetson/Dockerfile (same torch / torchvision / numpy / OpenCV versions; cu128 wheels with sm_120 instead of
# the Jetson cu126 wheels). pip checks the #sha256= fragment. scripts/sync_code.sh --check enforces the version match.
ARG TORCH_WHL_X86="https://download-r2.pytorch.org/whl/cu128/torch-2.8.0%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl#sha256=0c96999d15cf1f13dd7c913e0b21a9a355538e6cfc10861a17158320292f5954"
ARG TORCHVISION_WHL_X86="https://download-r2.pytorch.org/whl/cu128/torchvision-0.23.0%2Bcu128-cp310-cp310-manylinux_2_28_x86_64.whl#sha256=460bc8d70f63bdb433a7351decc2c1ae1903f7f378e4a7614fc8e8c97a5c36aa"
ARG NUMPY_VERSION="1.26.4"
ARG OPENCV_VERSION="4.10.0.84"

# A build has no GPU: anything compiled for CUDA during a build needs the architectures given explicitly
# (as the kit's starter/Dockerfile: common PC GPUs and the Blackwell server, 12.0). Nothing is compiled today.
ENV TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;12.0"

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        libopenblas0 libgomp1 libjpeg-turbo8 libpng16-16 \
    && rm -rf /var/lib/apt/lists/*

# PyTorch CUDA 12.8 wheels (they include sm_120 for Blackwell), by exact URL + hash as in the kit
RUN --mount=type=cache,target=/root/.cache/pip \
    pip3 install "${TORCH_WHL_X86}" "${TORCHVISION_WHL_X86}" "numpy==${NUMPY_VERSION}"

# Constrain torch/torchvision/numpy so later installs cannot replace the GPU build
RUN mkdir -p /opt/env && python3 -c "import importlib.metadata as m; \
print('\n'.join(f'{d}=={m.version(d)}' for d in ('torch','torchvision','numpy')))" > /opt/env/constraints.txt
ENV PIP_CONSTRAINT=/opt/env/constraints.txt

COPY requirements.txt /opt/env/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip3 install "opencv-contrib-python-headless==${OPENCV_VERSION}" -r /opt/env/requirements.txt

COPY gpu_check.py /opt/env/gpu_check.py
RUN python3 -c "import torch, torchvision, cv2, numpy; print('imports OK | torch', torch.__version__, '| cv2', cv2.__version__)"

# Offline at run time (--network none). Weights are read from the mounted /data/models (read-only); low_alt sets
# TORCH_HOME=/data/models/low_alt/torch itself (low_alt/locate.py), so the DINOv2 checkout and checkpoint live there.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/data/models/hf TORCH_HOME=/data/models/torch

# Environment only: code/ and models/ are mounted at /data/code and /data/models. No ENTRYPOINT; the harness starts
# /data/code/run serve (and /data/code/preprocess on this image when there is no preprocess image).
