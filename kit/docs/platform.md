# Platform and base image

## Target

| Component | Version |
|---|---|
| Hardware | Jetson Orin NX 16 GB (arm64), 15 W mode (`nvpmodel` mode 2) |
| JetPack / L4T | JetPack 6.x, 6.1 or later / L4T R36.4 |
| OS | Ubuntu 22.04 |
| Python | 3.10 |
| CUDA | 12.6 |
| cuDNN | 9.3 |
| TensorRT | 10.3 |

JetPack 6.0 and JetPack 7 are not compatible.

## The base image

The only function of the base image is to standardize execution on the
evaluation hardware. It holds the system stack and **no machine-learning
or vision libraries**:

- `nvcr.io/nvidia/l4t-cuda:12.6.11-runtime` (Ubuntu 22.04, Python 3.10)
- From the Jetson apt repository of NVIDIA for R36.4: cuDNN 9.3.0, CUPTI,
  TensorRT 10.3.0 (libraries, `trtexec`, Python bindings), `nvcc`, and the
  CUDA, cuDNN and TensorRT headers.

The Jetson apt repository stays configured. You can add other JetPack
packages (VPI, multimedia API, profilers) with `apt-get install`.

Size: approximately 2.4 GB to download, 4.1 GB on disk.

We give you the image as `uav-geoloc-base_jp6-arm64.tar.gz`. Load it
with `docker load`, and do not build it yourself. `base/published.json`
identifies it: the checksum of the file, and the chain ID of its layers.
`tools/freeze.py` uses the chain ID to check that a team image is built
`FROM` the published base. The chain ID is the same on all Docker image
stores. The image ID is not: `docker images` shows a different ID on
the classic and on the containerd image store.

You build your team image `FROM` the base image. You can install the libraries
that you want, subject to their licenses. `starter/Dockerfile` is an
optional example with PyTorch 2.8.0, torchvision 0.23.0 and OpenCV.

## Things to know

- **GPU PyTorch needs Python 3.10.** The Jetson PyTorch wheels
  (`pypi.jetson-ai-lab.io/jp6/cu126`) are for Python 3.10 only. The
  TensorRT Python bindings of JetPack are also for Python 3.10 only. With a
  different Python version, PyTorch runs on the CPU, unless you build it
  yourself.
- **`pip install torch` from pypi.org gives a CPU-only build on arm64.**
  The GPU builds come from the Jetson index. A later `pip install` can
  replace them without a warning. For this reason, the starter Dockerfile
  pins torch, torchvision and numpy. On an Orin, `harness/evaluate.py`
  gives a warning if PyTorch in your team image cannot find the GPU.
- **TensorRT engines.** An engine built on a different GPU or TensorRT
  version does not load. If you use TensorRT, build the engines during your
  `serve` start-up, before `READY` (not timed, see `interface/SPEC.md`).
  Keep them in `/tmp`.
- **`/tmp` is executable.** JIT-compiled kernels (PyTorch extensions,
  Triton, `nvcc` output) can run from `/tmp`. It is the only writable
  location.
- **Power mode.** All runs use 15 W. Latency at other modes (MAXN, MAXN
  SUPER) is not comparable. On a Jetson, `harness/evaluate.py` stops if
  the unit is not in nvpmodel mode 2 (`sudo nvpmodel -m 2`). Give
  `--any-power-mode` to run at another mode during development.
