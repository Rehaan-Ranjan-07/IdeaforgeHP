# Jetson setup: from `git clone` to a harness run

For a fresh Jetson Orin NX 16 GB (JetPack 6.x, L4T R36.4) with nothing of ours
installed. Apart from two things the team hands over, this repository is
everything you need:

1. the base image tar `uav-geoloc-base_jp6-arm64.tar.gz` (published by the organisers),
2. the assets folder: model weights, maps, prebuilt preprocessing banks, development frames
   (layout: `docs/jetson/ASSETS_LAYOUT.md`).

The organisers' kit (harness, freeze tool, interface document) is vendored
unmodified in `organiser_kit/`; `scripts/kit.sh` wraps it. Nothing in this
document needs sudo except the power mode and the docker install.

## 1. Prerequisites

- JetPack 6.x (L4T R36.4). Check: `head -n1 /etc/nv_tegra_release`.
- Docker with the buildx plugin and the NVIDIA runtime. JetPack ships the
  NVIDIA container runtime; confirm it with `docker info | grep -i nvidia`. If
  your user is not in the `docker` group: `sudo usermod -aG docker $USER`, then
  log in again.
- Python 3.10 (the JetPack default) and `git`.
- Power mode 15 W (the harness refuses to run otherwise, unless you pass
  `--any-power-mode`, which you should not for real tests):

      sudo nvpmodel -m 2
      nvpmodel -q          # must show mode 2

- Network is needed only for the image build (step 6: pip wheels, apt). Runs
  and preprocessing are offline.
- Disk: about 30 GB free for Docker (base, image, saved image tars), the assets
  folder (about 56 GB with the prebuilt banks and the map), and 20 GB for
  `runs/`.

## 2. Clone

    git clone <repository URL> ideaforge && cd ideaforge
    git checkout <branch you were told to test>

## 3. Load the base image

Copy the tar to the Jetson (anywhere, not into the repo), then:

    scripts/kit.sh load-base /path/to/uav-geoloc-base_jp6-arm64.tar.gz

This checks the tar's sha256 against `organiser_kit/base/published.json`, runs
`docker load`, then `check-base` (the loaded image has the published layers).
If it prints `BASE OK`, you are done. `scripts/kit.sh check-base` repeats the
check at any time. The tar is never committed.

## 4. Place the assets

Put the assets folder anywhere outside the repo, for example `~/jetson_assets`
(`models/ map/ preprocess/ dataset/`, see `docs/jetson/ASSETS_LAYOUT.md`).

- Do NOT copy it into the repo and do NOT symlink it into the repo: Docker
  bind mounts cannot follow symlinks that leave the mounted folder, and the
  harness mounts `models/`, `map/` and `preprocess/` straight from it.
- You pass it with `ASSETS=...`. The container then sees `models/` at
  `/data/models`, `map/` at `/data/map`, `preprocess/` at `/data/preprocess`
  and one image at a time of `dataset/` at `/data/dataset`.

If the folder ships a `SHA256SUMS`, check it once after copying (about 50 GB
are hashed, so this takes a while):

    scripts/jetson_check.sh --assets ~/jetson_assets --verify-hashes

## 5. Check the machine

    export ASSETS=~/jetson_assets
    scripts/jetson_check.sh

Read-only: it never uses sudo and changes nothing. It prints PASS, WARN or
FAIL per item and exits non-zero on any FAIL. It checks: aarch64 and L4T R36.4,
power mode 2 / 15 W, python 3.10, docker, buildx and the nvidia runtime, free
disk, the base image is loaded and is the published one, the repository checks
(`scripts/check_guidelines.py`), and the assets against
`docs/jetson/assets_manifest.txt` (required paths FAIL, optional ones WARN).
It cannot tell whether the GPU works inside a container, whether TensorRT
engines build, or how fast anything is: only the runs below show that.

Expected WARNs on a normal setup: `models/samf/tad_x2_epoch13.pth` (optional,
see Troubleshooting) and `preprocess/highalt/maps.json` until step 9 is done.
On a PC, `--dev-pc` turns the Jetson-only checks into WARN.

## 6. Build the team image

    scripts/kit.sh build-jetson

Builds `docker/jetson` `FROM` the published base into `ideaforge-jetson:dev`
(override with `IMAGE=...`). It installs PyTorch 2.8.0 / torchvision 0.23.0
(Jetson wheels), OpenCV and the dependencies pinned in the Dockerfile, so it
needs network and takes a while. `code/` and the models are not in the image:
they are mounted at run time, so you rebuild only when dependencies change.
GPU steps (engines) are never done at build time. Then confirm the GPU is
visible to PyTorch in the image:

    docker run --rm --runtime nvidia --entrypoint python3 ideaforge-jetson:dev /opt/starter/gpu_check.py

## 7. Smoke test, then the real frames

Synthetic data first (proves the harness, the mounts and the protocol; no
accuracy meaning):

    scripts/kit.sh sample 3
    scripts/kit.sh eval --limit 3

(`scripts/kit.sh smoke` is the QEMU CPU variant for a PC; on the Jetson use
`eval`.) Without `ASSETS`, `eval` reads `sample/map` and `sample/dataset`.
With the real assets:

    export ASSETS=~/jetson_assets
    scripts/kit.sh eval --limit 10

With `ASSETS` set, `eval` defaults to `--map $ASSETS/map`, `--dataset
$ASSETS/dataset`, `--models $ASSETS/models`, `--preprocess $ASSETS/preprocess`
and, if the file exists, `--ground-truth $ASSETS/dataset/ground_truth_kit.csv`.
Any flag you add after `eval` wins over these defaults. `--shuffle 1` checks
that answers do not depend on the order.

Test each altitude pipeline on its own with the split lists
(`dataset/split_low_alt_lt500m.txt`, `split_high_alt_ge500m.txt`, one file name
per line; the harness has no list option, so make a small dataset folder
outside the repo that holds the filtered metadata and points at the images):

    mkdir -p ~/geoloc_work/low && cd ~/geoloc_work/low
    awk -F, 'NR==FNR {keep[$1]=1; next} FNR==1 || ($1 in keep)' \
        "$ASSETS/dataset/split_low_alt_lt500m.txt" "$ASSETS/dataset/metadata.csv" > metadata.csv
    ln -sfn "$ASSETS/dataset/images" images
    cd - && DATASET=~/geoloc_work/low scripts/kit.sh eval --limit 20

Repeat with `split_high_alt_ge500m.txt` in `~/geoloc_work/high`. The high
pipeline needs `preprocess/highalt/` (step 9) and the DEM in
`models/dem/` (declared public data; see `docs/jetson/ASSETS_LAYOUT.md`). The
harness scores against `ground_truth_kit.csv` by file name, so the extra rows
do no harm; run each band separately to get the score per altitude band.

Each run writes `runs/<timestamp>/` (results, timing, `summary.json`,
`score.json`, `serve.stderr.log`). `runs/` is gitignored except the small
summaries.

## 8. Run map preprocessing through the harness

This tests `code/preprocess` the way the organisers run it (on their GPU server;
here it exercises the same code on the Jetson). Always into a WRITABLE run
folder, never into the prebuilt `preprocess/`:

    scripts/kit.sh eval --run-preprocess --out ~/geoloc_work/pre1 --limit 20

With `--run-preprocess` the harness runs `code/preprocess` with an empty,
writable `/data/preprocess` inside the run folder (`~/geoloc_work/pre1/preprocess/`,
log `preprocess.log` beside it), then serves from that output, not from
`$ASSETS/preprocess` (the `--preprocess` default is ignored). Its time and
output size are recorded in `summary.json` (`preprocess_s`, `storage_bytes`).
Starting from an empty folder, every step runs: pyramid, SAMF tiles, Config A
tiles, whitening, and the high-altitude map copies. The whole map takes hours.

What a re-run skips (read from `code/preprocess` and `code/map_prep`; the
driver always starts at the first step, it has no option to run a single one):
a finished pyramid level (its `.done` marker), a tile level whose `.npz` already
exists, and a high-altitude map whose copies verify. Whitening is always
learned again. So re-running into a folder that already holds results is
fast and says nothing about the build time; for a whole-map timing use a new
empty `--out`.

## 9. High-altitude map copies for the prebuilt assets

The prebuilt `preprocess/` of the assets folder holds the low-altitude banks
only. The high-altitude pipeline also needs `preprocess/highalt/`, which
`code/preprocess` writes as its last step (`python3 -m map_prep.highalt_prep`).
The driver cannot run only that step, so run the step itself, inside the image
(CPU only, offline, writes only under `preprocess/highalt/`):

    docker run --rm --network none --read-only --tmpfs /tmp:size=8g,exec -e HOME=/tmp \
        -v "$ASSETS/map:/data/map:ro" -v "$PWD/code:/data/code:ro" \
        -v "$ASSETS/preprocess:/data/preprocess" \
        -e GEOLOC_DATA_ROOT=/data -w /data/code \
        --entrypoint python3 ideaforge-jetson:dev -m map_prep.highalt_prep

It reuses a finished base copy, skips a map whose cache verifies, and its
`--verify` flag re-hashes without changing anything. This is the only step
that writes into the assets' `preprocess/` folder, and only into its
`highalt/` subfolder. If you want the assets untouched, copy `preprocess/`
somewhere writable first and pass `--preprocess <copy>` to `eval`.

## 10. Freeze

    scripts/kit.sh freeze

Runs the kit's `tools/freeze.py` on the repo (`code/`, `models/`,
`preprocess/`) and the image `ideaforge-jetson:dev`, writes `frozen/`
(gitignored) and prints the freeze value. Do this only for the real
submission; `frozen/` is the submission, back it up and do not change it. The
updated kit due 4 Dec 2026 may change the freeze layout (see
`organiser_kit/README_REPO.md`).

The command also writes `frozen/FREEZE_VALUE.txt`, the sha256 of
`frozen/freeze.json` (the freeze value). Commit those two files, and only
those, through a PR. `solution.tar` and the image tars stay out of git
(`.gitignore` and `scripts/check_guidelines.py` enforce it). To verify a
delivered `frozen/` folder against the repo, put it at `frozen/` and run:

    scripts/kit.sh freeze-check            # uses the committed frozen/FREEZE_VALUE.txt
    scripts/kit.sh freeze-check <value>    # or compare with a value you were given

## 11. What to record per run

- Score and match counts per altitude band (the low and the high run
  separately), from `score.json` and `summary.json`.
- Latency per image: every answer under 30 s (`latency_max_s`, `late`,
  `timeouts` in `summary.json`; per-image values in `timing.csv`).
- Peak memory (`profile.mem_peak_mib`, machine-wide; the GPU shares the 16 GB)
  and idle memory, and the start-up time to READY (`startups_s`).
- Crashes, restarts and malformed lines (`crashes`, `restarts`, `malformed`).
- Preprocessing time and output size when `--run-preprocess` was used.
- The commit hash, the base image digest and the power mode of the run.

## Troubleshooting

- Base image missing or "not the published base": `scripts/kit.sh load-base
  <tar>` again. Do not rebuild the base on the Jetson; the freeze and the
  evaluation check its layers against `organiser_kit/base/published.json`.
  A team image not built `FROM` it is refused by `freeze`.
- `docker: unknown runtime nvidia` / GPU not visible: the NVIDIA container
  runtime is not set up; the harness runs with `--runtime nvidia` on a Jetson.
  A PyTorch that cannot see the GPU is announced by the harness as a warning
  (`torch.cuda.is_available() is False`): the image got a CPU torch.
- Harness stops with a power-mode message: `sudo nvpmodel -m 2`.
- `weights_only` / "Unsupported global" errors: the checkpoint is not the one
  expected (wrong file or a damaged copy). The thermal checkpoint is loaded
  with `weights_only=True` on purpose. Compare the file with the assets
  `SHA256SUMS` (`--verify-hashes`); do not change the loading code.
- Something tries to download (torch.hub, network errors in
  `serve.stderr.log`): the runs are offline (`--network none`). Offline
  `torch.hub` needs the complete `models/torch/hub/` (DINOv2 code folder,
  `checkpoints/dinov2_vitb14_pretrain.pth`, `trusted_list`);
  `jetson_check.sh` lists any missing part.
- TAD checkpoint (`models/samf/tad_x2_epoch13.pth`) missing: optional, not an
  error, provided your checkout contains the change that makes it optional
  (PR 72, merged on `jetson`; check with `ls tests/test_tad_optional.py`).
  Without the file a WARNING is printed and tiles are area-average pooled to
  256 px, which is what `GEOLOC_TAD=off` does. On an older checkout
  `code/preprocess` stops with `FileNotFoundError`.
- A mount that looks empty in the container: the asset folder is inside a
  symlink chain that leaves the mounted folder; use real folders
  (`jetson_check.sh` flags it).
- The high-altitude frames all answer `no_match`: `preprocess/highalt/` or the
  DEM tiles are missing (step 9, `models/dem/`).
- Out of memory or `/tmp` full: `/tmp` is an 8 GB tmpfs that shares the 16 GB;
  close other programs and re-run with a lower `--limit` to find the frame.
