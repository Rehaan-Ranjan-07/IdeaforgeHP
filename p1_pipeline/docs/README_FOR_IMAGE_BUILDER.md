# For whoever builds the Docker images from this zip

You do not need to understand the method. You need the layout, the two entry points and the environment.

## What is in the zip
```
code/    run  preprocess  constants.json  geoloc/  mapprep/  rule/  requirements/
models/  samf/  configA/  thermal/  torch/  minima/  dem/ (empty until the region is released)
docs/    DECLARATIONS.md  PLATFORM_DIFFERENCES.md  PREPROCESS_README.md  DECISIONS.md  THIRD_PARTY.txt  licenses/
MANIFEST.sha256   (check it after extracting)
```
Mount points the organisers use: `/data/code` (this `code/`), `/data/models` (this `models/`), `/data/map`, `/data/preprocess`, `/data/dataset`. Everything except `/tmp` is read-only
while serving; `/data/preprocess` is writable only while `preprocess` runs. `/tmp` is in memory (8 GB) and shares the 16 GB with everything.

## Entry points
* `python3 /data/code/preprocess`   (no arguments, offline) builds the map files, log at `/data/preprocess/preprocess.log`. Needs the NVIDIA GPU.
* `python3 /data/code/run serve`    prints `READY`, then answers one `RESULT,...` line per metadata row on stdin. Details are in the docstring of `code/run`.
Make both files executable (`chmod +x`): a zip made on Windows does not keep the flag. `code/run` has a Python shebang, call it with the image's Python 3.11.

## Environment
* Python 3.11. One environment runs everything: `code/requirements/lock-x86_64-union.txt` is the exact, validated set for x86_64 (CUDA 12.6 wheels).
* On the Jetson: PyTorch and torchvision must be NVIDIA's JetPack build (the lock's torch/torchvision lines do not apply). Please tell us EARLY if any other package has no aarch64 wheel
  (candidates to check: rasterio, pyproj, opencv-python, timm, kornia 0.6.11, pytorch-lightning, h5py).
* Offline: set `HF_HUB_OFFLINE=1`; `TORCH_HOME` is set by the code to `/data/models/torch`. Nothing is downloaded at run time.
* The code reads its settings from `code/constants.json`; paths come from `geoloc/config.py` (`/data/...`; the variable `GEOLOC_DATA_ROOT` exists only for local tests).

## Quick local test without the organisers' harness
`harness_local/run_eval.py` (in the data bundle) starts `run serve`, sends metadata rows one at a time, times every answer against the 30 s limit and prints latency and accuracy by altitude.
