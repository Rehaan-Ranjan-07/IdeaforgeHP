# IdeaforgeHP

Final code submission for the UAV visual geo-localisation challenge. The target
is a Jetson Orin NX (linux/arm64, JetPack 6). We ship an image that is the
environment only, built FROM the organizers' published base image; the harness
mounts our code and weights at run time. The Docker setup comes from the
Idea4G reference repo.

## Layout

| Path | Contents |
|---|---|
| `container/` | Image build context: `Dockerfile`, `requirements.txt`, `gpu_check.py` |
| `kit/` | Organizers' kit: base image files, harness, interface spec, `tools/freeze.py` (see `kit/README.md`) |
| `scripts/` | Wrappers: `build_arm64.sh`, `eval_pc.sh`; `bench_preprocessing.py` (per-stage latency); `check_guidelines.py` (CI) |
| `code/` | Our solution. `code/run` is the entry point; `code/preprocessing/` is the per-frame preprocessing chain (see `code/README.md`) |
| `models/` | Weights and large files (gitignored, see `models/README.md`) |

## Branches and workflow

```
feature branch ──PR──► dev ──(tested on the Orin NX 16 GB)──PR──► main
```

- **`main`** is the final submission. Nothing is committed to it directly, and it only
  receives `dev`, through a pull request, after `dev` has been tested on a Jetson Orin
  NX 16 GB (the evaluation device). The temporary Orin Nano 8 GB is not enough: its
  latency and power are only a proxy.
- **`dev`** is the integration branch. Every feature or fix is a branch off `dev` and a
  pull request into `dev`.
- **CI** (`.github/workflows/guidelines.yml`) runs the unit tests and
  `scripts/check_guidelines.py` on every pull request into `main` or `dev`.
- **Merging:** a pull request is merged only on an explicit go-ahead from the team. Its
  branch is deleted after the merge (`gh pr merge --merge --delete-branch`).
- **Stacked pull requests** (B is based on A's branch): point every child at `dev`
  *before* merging the parent with `--delete-branch`. Deleting a branch that another
  pull request uses as its base makes GitHub close that pull request.
- **Release to `main`:** on the Orin NX 16 GB, rebuild the image from `dev`, run
  `scripts/eval_pc.sh --arm64` on the development data, record the numbers in
  "What `dev` contains" below, then open the `dev` → `main` pull request.

## What `dev` contains

`dev` is ahead of `main` by the per-frame preprocessing chain (pull requests #14–#17 and
the fixes in #19). The map matcher is not written yet, so every frame is still answered
`no_match`: the chain runs, is timed, and its output is ready for the matcher.

### The chain (`code/preprocessing/`, called from `code/run`)

| Step | Module | What it does |
|---|---|---|
| 1. Thermal denoise | `thermal_prep.py`, `restormer_arch.py` | Day/night detection, devignetting (day and night profiles from `camera_maps.npz`), destriping, then a 1-channel Restormer denoiser, on the raw sensor grid |
| 2. Camera model | `camera.py`, `geometry.py` | Pinhole/fisheye camera with Brown lens distortion; body-to-NED rotation from yaw, pitch and roll (camera hard-mounted, looking down) |
| 3. Rectify | `rectify.py` | Warps the frame to a north-up, metric, top-down image. Undistortion and resolution matching are one remap |
| 4. DEM block | `dem.py`, `dem_block.py` | Ground height from Copernicus GLO-30 tiles. A gate decides how much of the DEM correction to trust: none below 400 m above take-off, full from 800 m, and at any altitude when the terrain clearly differs from the take-off point. Hilly footprints get a per-cell terrain ortho |

`load()` builds the chain and warms it up on a dummy frame before `READY`.
`localize_one()` runs it and logs the stage times to stderr. If the weights are missing,
`load()` logs the error and every frame is answered `no_match`, so the protocol still holds.
`dem_gate.py` is a standalone, documented copy of the gate rules; `dem_block.py` does not
import it.

### Weights and data in `models/` (gitignored, not in the repo)

| Path | Content |
|---|---|
| `models/preprocessing/restormer_thermal_merged.pth` | Restormer weights (about 100 MB) |
| `models/preprocessing/camera_maps.npz` | Vignetting maps of the sensor |
| `models/dem/*.tif` | Copernicus GLO-30 tiles, 1x1 degree (N19 E073 for Dahisar, N27 E071 for Pokaran) |

The image needs `rasterio` (pinned in `container/requirements.txt`), so rebuild it after
checking out `dev`: `scripts/build_arm64.sh --tag ideaforgehp:dev`.

### Test results (2026-11-27, temporary Orin Nano 8 GB, 15 W)

Run in the image built from `dev`, through the official harness (`scripts/eval_pc.sh
--arm64 --any-power-mode --limit 50`: offline, read-only, GPU), on the first 50 frames of
each development flight. The full 500 frames of each flight were also run through the
chain with `scripts/bench_preprocessing.py`, with the same timings and no errors.

| Per frame | Dahisar (100–350 m) | Pokaran (100–2000 m) |
|---|---|---|
| Latency mean / p95 / max | 1.405 / 1.412 / 1.420 s | 1.404 / 1.412 / 1.413 s |
| of which Restormer denoise | 1.35 s | 1.35 s |
| of which DEM block | 50 ms | 50 ms |
| of which devignette + destripe | 35 ms | 35 ms |
| Start-up to `READY` | 7.5 s | 7.4 s |
| Peak RAM, whole machine (CPU + GPU) | 3200 MiB (idle 1446) | 3185 MiB (idle 1396) |
| Power mean / peak (`VDD_IN`) | 9.2 / 9.6 W | 9.2 / 9.9 W |
| Energy | 13.0 J | 13.0 J |
| DEM decisions (all 500 frames) | flat on every frame (low and flat: the DEM is never applied) | DEM applied on 357, full weight on 214, terrain ortho on 21 |
| Harness | VALID, 0 restarts, 0 timeouts | VALID, 0 restarts, 0 timeouts |

- The chain uses under 5 % of the 30 s limit per frame; the Restormer is 96 % of it.
  `ThermalPrep(half=True)` (fp16) brings the frame to about 0.83 s, but its accuracy
  has not been checked against fp32, so it is off.
- The solution adds about 1.75 GiB of memory above idle.
- **Not yet measured on the Orin NX 16 GB** (the evaluation device, 15 W = nvpmodel mode
  2). Replace this table with those numbers before `dev` is merged into `main`.

## Prerequisites

- Docker with buildx (BuildKit). The Dockerfile uses `--mount=type=cache`.
- On x86, QEMU binfmt for arm64 (needed again after a reboot):
  `docker run --privileged --rm tonistiigi/binfmt --install arm64`
- The organizers' base tar, `uav-geoloc-base_jp6-arm64.tar.gz`, in the repo root.

## Load the base image

The base must be the published one; it is never built ourselves, because
`freeze.py` checks its layer chain ID.

```
sha256sum uav-geoloc-base_jp6-arm64.tar.gz   # must equal file_sha256 in kit/base/published.json
docker load -i uav-geoloc-base_jp6-arm64.tar.gz
python3 kit/tools/freeze.py --check-base     # must print BASE OK
```

## Build

```
scripts/build_arm64.sh            # builds ideaforgehp:dev from container/ (slow, emulated)
scripts/build_arm64.sh --tag X    # another tag
```

The script checks Docker, QEMU, and the base first. The build has no GPU:
nothing in the Dockerfile may call CUDA, build TensorRT engines or compile
from source.

## Smoke test (PC, QEMU, CPU)

```
scripts/eval_pc.sh --arm64 --limit 3
```

Runs the official harness offline and read-only on a synthetic sample set. It
proves only that the image starts and answers; a score of 0 on synthetic data
means nothing. Pass `--map DIR --dataset DIR` for real data. Output goes to
`runs/<timestamp>/`.

On a Jetson both scripts run natively (no QEMU): `build_arm64.sh` builds on
the device and `eval_pc.sh --arm64` runs the image on the GPU. A Jetson whose
15 W mode is not nvpmodel mode 2 (an Orin Nano 8 GB uses mode 0) needs
`--any-power-mode`; its latency is only a proxy for the Orin NX 16 GB.

## On a Jetson Orin

After `docker save` / `docker load` of the image:

```
docker run --rm --runtime nvidia --entrypoint python3 ideaforgehp:dev /opt/base/first_boot_check.py   # CUDA, cuDNN, TensorRT
docker run --rm --runtime nvidia --entrypoint python3 ideaforgehp:dev /opt/starter/gpu_check.py       # PyTorch on the GPU
```

## Plugging in new code

1. `code/run` keeps the serve loop; the solution lives in `load()` and
   `localize_one()`. The matcher goes where `localize_one()` has its TODO, after the
   preprocessing chain. The contract is in `kit/interface/SPEC.md`.
2. Put weights in `models/`. `code/` and `models/` are mounted at run time
   (`/data/code`, `/data/models`), so changing them needs no rebuild.
3. Only if a Python dependency changes: add an exact-pinned arm64 (cp310)
   wheel to `container/requirements.txt` and rebuild. torch, torchvision and
   numpy are frozen by the image.

## Rules

- The evaluation runs with `--network none` and a read-only file system.
  Nothing may download at run time; weights come from `models/`, `code/` or the image.
- TensorRT engines are not stored. They are built during `serve` start-up, into
  `/tmp`, because an engine built on another GPU or TensorRT version will not load.
