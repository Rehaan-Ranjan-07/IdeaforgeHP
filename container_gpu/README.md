# container_gpu

x86_64 GPU-server image (accuracy-only run) for the same pipeline as `../container_jetson`. Same models, weights,
thresholds and decision logic; only platform-forced differences. **`code/` and `models/` here are copies** made by
`scripts/sync_code.sh` from `../container_jetson` (never edit them; change the source and re-sync). `code/` is committed
so the repo holds the exact code the GPU image was tested with; `models/` is not (weights live in `../container_jetson/models`).

## Status
**Re-tested on 6 Dec 2026 on the official base** (`uav-geoloc-base_x86-twin.tar.gz`, sha256 `ae1ef670...2624d`, CUDA 12.8.1,
cuDNN 9.10.2, TensorRT 10.9) with `code/` re-synced to main (low_alt 2.1.1, router 1.2.0, 750 m split) and the Drive
`weights.tar`. Same RTX 5060 laptop, Pokhran dev set (500 images), harness with `--run-preprocess`, `--network none`.

| | Result |
|---|---|
| Image `team5624-gpu:merge` | builds; `pip check` clean; `gpu_check.py --scan` SCAN OK |
| Preprocessing | exit 0 in **72.4 min** (SAMF tiles 25.1, Config A 38.3, whitening 3.0); `pre/` 22 GB incl. map cache |
| Serve | VALID; READY 46.2 s; 1.47 s per image on average, 2.7 s max; 0 restarts, late answers, timeouts, crashes |
| Pokhran dev score (750 m split) | 471/500 answered, 4015 points, accuracy **0.803** (95% CI 0.770-0.834), **48.18 / 60** |

Median error 10.1 m, p90 28.7 m. Not run: `--shuffle 1`, a Jetson run on the same `pre/`.

First run: built and tested on 4 Dec 2026 on an **NVIDIA GeForce RTX 5060** laptop GPU (Blackwell, compute capability 12.0, 8 GB),
driver 595.99.02, Docker 29.9.2. Map: the two Pokhran dev tiles (2.3 GB). Dev set: Pokhran, 500 images.

| | Result |
|---|---|
| Image `team5624-gpu:dev` | 30.0 GB (`docker image inspect`), FROM `uav-geoloc-base:x86-twin` |
| `gpu_check.py --scan` | SCAN OK: all kernels run; 20 of 321 CUDA libraries checked for sm_120 code (cuFFT by a runtime test) |
| Preprocessing run time | about **64 min** from scratch: high_alt 2.1 min, pyramid 2.0, SAMF tiles 19.6, Config A tiles 37.4, whitening 2.8 |
| `pre/` size | **7.2 GB** (low_alt 6.47 GB, high_alt 0.7 GB) |
| Serve | READY in 33.5 s; 2.1 s per image on average, 4.8 s max; 0 restarts or timeouts; memory peak 13.8 GB |
| Pokhran dev score (500 m split, older code) | 462/500 answered, 3833 points, accuracy **0.767** (95% CI 0.729-0.802), 46.0 / 60 |

Preprocessing ran with `/data/models` read-only and `--network none`, as on the server. The time adds the steps of two
runs (the first stopped at Config A, the second reused the pyramid and SAMF tiles).
- `models/low_alt/` and `models/dem/` are not in `container_jetson/models/` yet; without them low-altitude frames answer `no_match`.

## Platform differences
| | Jetson | GPU server |
|---|---|---|
| Base image | `uav-geoloc-base:jp6-arm64` | `uav-geoloc-base:x86-twin` |
| CUDA / cuDNN / TensorRT | 12.6 / 9.3 / 10.3 | 12.8 / 9.10 / 10.9 |
| torch, torchvision | 2.8.0, 0.23.0 (Jetson cu126 wheels) | 2.8.0, 0.23.0 (cu128 wheels, include sm_120) |
| Docker flag | `--runtime nvidia` | `--gpus all` |
| numpy, OpenCV, `requirements.txt` | identical | identical (`sync_code.sh --check` enforces it) |

## Build and test
1. `sha256sum uav-geoloc-base_x86-twin.tar.gz` must equal `ae1ef67071577c21786e627adf10894327de66ffe6ca1f74ac6e04f32f92624d`;
   `docker load -i uav-geoloc-base_x86-twin.tar.gz`. (`freeze.py --check-base` does not apply: `base/published.json` lists only the
   arm64 base, and the kit calls the x86 twin a development image that is never submitted.)
2. `scripts/sync_code.sh && scripts/sync_code.sh --check`
3. `docker build -t team5624-gpu:dev .`
4. `docker run --rm --gpus all --entrypoint python3 team5624-gpu:dev /opt/env/gpu_check.py`
5. From the kit root:
   `python3 harness/evaluate.py --image team5624-gpu:dev --code container_gpu/code --models container_gpu/models --preprocess pre/ --run-preprocess --map <map> --dataset <dev set>`
