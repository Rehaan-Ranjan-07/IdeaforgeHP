# Jetson Orin NX 16 GB (JetPack 6.x / L4T R36.4, CUDA 12.6, TensorRT 10.3, Python 3.10).
# FROM the organisers' base image (docker load -i uav-geoloc-base_jp6-arm64.tar.gz); do not rebuild the base.
# Needs BuildKit. Build: docker build -t team5624-jetson:<tag> .   Check: python3 <kit>/tools/freeze.py --check-base team5624-jetson:<tag>
# (BASE OK = built FROM the published base; freeze.py refuses anything else). Steps and rules: tools/build_and_freeze_jetson.sh,
# SUBMISSION_CHECKLIST.md.
ARG BASE_IMAGE=uav-geoloc-base:jp6-arm64
FROM ${BASE_IMAGE}

# Pins match the end-term kit's base/versions.env and starter/Dockerfile
ARG TORCH_WHL="https://pypi.jetson-ai-lab.io/jp6/cu126/+f/62a/1beee9f2f1470/torch-2.8.0-cp310-cp310-linux_aarch64.whl#sha256=62a1beee9f2f147076a974d2942c90060c12771c94740830327cae705b2595fc"
ARG TORCHVISION_WHL="https://pypi.jetson-ai-lab.io/jp6/cu126/+f/907/c4c1933789645/torchvision-0.23.0-cp310-cp310-linux_aarch64.whl#sha256=907c4c1933789645ebb20dd9181d40f8647978e6bd30086ae7b01febb937d2d1"
ARG CUSPARSELT_URL="https://developer.download.nvidia.com/compute/cusparselt/redist/libcusparse_lt/linux-aarch64/libcusparse_lt-linux-aarch64-0.7.1.0-archive.tar.xz"
ARG CUSPARSELT_SHA256="d3b0a660fd552e0bd9a4491b15299d968674833483d5f164cfea35e70646136c"
ARG NUMPY_VERSION="1.26.4"
ARG OPENCV_VERSION="4.10.0.84"

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        libopenblas0 libgomp1 libjpeg-turbo8 libpng16-16 \
    && rm -rf /var/lib/apt/lists/*

# PyTorch Jetson GPU wheels (pypi.org serves a CPU-only arm64 build) + cuSPARSELt
RUN --mount=type=cache,target=/root/.cache/pip \
    set -eu; \
    curl -fsSL "${CUSPARSELT_URL}" -o /tmp/cusparselt.tar.xz; \
    echo "${CUSPARSELT_SHA256}  /tmp/cusparselt.tar.xz" | sha256sum -c -; \
    mkdir -p /tmp/cusparselt; \
    tar -xJf /tmp/cusparselt.tar.xz -C /tmp/cusparselt --strip-components=1; \
    cp -a /tmp/cusparselt/lib/*.so* /usr/local/cuda/lib64/; \
    rm -rf /tmp/cusparselt*; ldconfig; \
    pip3 install "${TORCH_WHL}" "${TORCHVISION_WHL}" "numpy==${NUMPY_VERSION}"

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

# Environment only: code/ and models/ are mounted at /data/code and /data/models. No ENTRYPOINT; the harness starts /data/code/run serve.
