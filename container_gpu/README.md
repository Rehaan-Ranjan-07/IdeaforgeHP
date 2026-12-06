# container_gpu

x86_64 GPU-server image (`team5624-gpu:<tag>`, linux/amd64) for the same pipeline as `../container_jetson`. It runs
`serve` on the evaluation server (accuracy only) and `code/preprocess` (SPEC 1, SPEC 4: there is no separate preprocess
image). Same code, models, weights, thresholds and decision logic as the Jetson image; only the platform-forced
differences below. A freeze needs it: `freeze.py` stops without `--image-x86` (`../container_jetson/SUBMISSION_CHECKLIST.md` §6-7).

**`code/` here is a copy** made by `scripts/sync_code.sh` from `../container_jetson/code` (the single source; never edit it
here, change the source, commit, re-sync). It is committed so the hand-over has the source next to this Dockerfile (GL p3).
`models/` is not committed: the weights are listed in `../container_jetson/models/README.md` and shipped in
`frozen/solution.tar`. The submitted code is the one `solution.tar` that both images run (`stage_submission.py` stages it from
`container_jetson/`), so the two platforms cannot run different code.

## Status
| Code | Tested on x86 | Result |
|---|---|---|
| main a5aeadd (high_alt 11.0.0, low_alt 4.0.0: fixed preprocessing order per pipeline, no CLAHE; router 1.2.0, 750 m split): the current `code/` | **not yet** | re-test pending (steps below) |
| low_alt 2.1.1, router 1.2.0, 750 m split, official x86 base (6 Dec) | RTX 5060 laptop | Pokhran dev 471/500 answered, accuracy 0.803 (95% CI 0.770-0.834), **48.18 / 60**; median 10.1 m, p90 28.7 m |
| older code, 500 m split, locally loaded base (4 Dec) | RTX 5060 laptop | 462/500 answered, accuracy 0.767, 46.0 / 60; `--shuffle 1` gives the same 3833 points (answers order-independent) |

Both runs: NVIDIA GeForce RTX 5060 laptop GPU (Blackwell, compute capability 12.0, 8 GB), Docker 29.9.2, the official kit
harness with `--network none` and `/data/models` read-only, Pokhran dev set (500 images), map = the two Pokhran dev tiles.

| 6 Dec run (official base `ae1ef670...2624d`, CUDA 12.8.1, cuDNN 9.10.2, TensorRT 10.9, Drive `weights.tar`) | |
|---|---|
| Image | builds; `pip check` clean; `gpu_check.py --scan` SCAN OK |
| Preprocessing (`--run-preprocess`) | exit 0 in **72.4 min** (SAMF tiles 25.1, Config A 38.3, whitening 3.0); `pre/` 22 GB incl. map cache |
| Serve | VALID; READY 46.2 s; 1.47 s per image on average, 2.7 s max; 0 restarts, late answers, timeouts, crashes |
| Memory peak (harness) | 25.9 GB; the idle reading is already 18.6 GB, so it likely includes page cache (not checked) |

Those runs installed torch from the cu128 index (`torch==2.8.0`); the Dockerfile now installs the same 2.8.0+cu128 wheels by
the kit's exact URL + sha256 (`base/versions.env`). Not run yet: a Jetson run on the same `pre/` (SPEC 5 step 4).

## Platform differences
| | Jetson | GPU server |
|---|---|---|
| Base image | `uav-geoloc-base:jp6-arm64` (`base/published.json`) | `uav-geoloc-base:x86-twin` (`base/published_x86.json`) |
| CUDA / cuDNN / TensorRT | 12.6 / 9.3 / 10.3 | 12.8.1 / 9.10.2 / 10.9 |
| torch, torchvision | 2.8.0, 0.23.0 (Jetson cu126 wheels) | 2.8.0+cu128, 0.23.0+cu128 (include sm_120) |
| Docker GPU flag | `--runtime nvidia` | `--gpus all` |
| numpy, OpenCV, `requirements.txt` | identical | identical (`sync_code.sh --check` enforces it; the pins also resolve unchanged as x86_64 manylinux wheels, although the file's header names aarch64) |
| `TORCH_CUDA_ARCH_LIST` (build-time only, nothing is compiled) | not set | `7.5;8.0;8.6;8.9;9.0;12.0`, as the kit's starter |

## Build, check, test, freeze
Run on an x86_64 machine with an NVIDIA GPU (Blackwell if available). `<kit>` = the end-term team kit, `<repo>` = this repository.
1. Base: `sha256sum uav-geoloc-base_x86-twin.tar.gz` must equal `ae1ef67071577c21786e627adf10894327de66ffe6ca1f74ac6e04f32f92624d`;
   `docker load -i uav-geoloc-base_x86-twin.tar.gz`; `python3 <kit>/tools/freeze.py --check-base uav-geoloc-base:x86-twin` prints BASE OK.
2. Code: `scripts/sync_code.sh && scripts/sync_code.sh --check` (prints `sync OK`; it refuses uncommitted changes in `../container_jetson`).
3. Build (same `<tag>` as the Jetson image, checklist I9):
   `docker build --platform linux/amd64 -t team5624-gpu:<tag> .`, then
   `python3 <kit>/tools/freeze.py --check-base team5624-gpu:<tag>` (BASE OK) and
   `docker image inspect -f '{{.Os}}/{{.Architecture}}' team5624-gpu:<tag>` (`linux/amd64`).
   Keep Docker's default gzip layers (freeze.py refuses zstd).
4. GPU check: `docker run --rm --gpus all --entrypoint python3 team5624-gpu:<tag> /opt/env/gpu_check.py --scan` must end
   with `SCAN OK`. It always checks the torch build for the server GPU (sm_120); the kernel and library tests run on the
   local GPU, and say so when it is not sm_120.
5. Dev test, from `<repo>`: `python3 <kit>/harness/evaluate.py --image team5624-gpu:<tag> --code container_gpu/code
   --models <models folder> --preprocess pre/ --run-preprocess --map <map> --dataset <dev set>` (`<models folder>` = the full
   folder that `../container_jetson/tools/stage_submission.py --check-only` accepts). The harness runs the image as the
   server does: `--network none --read-only --tmpfs /tmp:size=8g,exec -e HOME=/tmp --shm-size=2g --gpus all`, `code/` and
   `models/` mounted read-only, ENTRYPOINT ignored, `/data/code/run serve` started.
6. Freeze (`../container_jetson/SUBMISSION_CHECKLIST.md` §6-7): both images in one Docker store (`docker save team5624-gpu:<tag>`
   and `docker load` it on the freeze machine, or the other way round), then
   `python3 <kit>/tools/freeze.py <team> --image team5624-jetson:<tag> --image-x86 team5624-gpu:<tag> --team 5624 --public-datasets "<as in the report>"`;
   test with `evaluate.py --submission <team> --run-preprocess --preprocess pre/ --map <map> --dataset <dev set>` here, then
   on the Jetson with the same `pre/`.

The guidelines (GL p1-2) describe an image with the code inside and an input-folder entry point; the kit's SPEC, which
takes precedence, mounts `code/` and `models/` and talks `run serve` over stdin. Both images follow the SPEC.
