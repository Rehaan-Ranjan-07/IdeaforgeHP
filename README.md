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
| `scripts/` | Wrappers: `build_arm64.sh`, `eval_pc.sh` |
| `code/` | Our solution; `code/run` is the entry point (currently a placeholder to be replaced) |
| `models/` | Weights and large files (gitignored, see `models/README.md`) |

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

1. Replace the placeholder logic in `code/run`: implement `load()` and
   `localize_one()`. The contract is in `kit/interface/SPEC.md`.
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
