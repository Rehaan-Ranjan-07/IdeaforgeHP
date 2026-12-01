# For whoever builds the Docker images

You do not need to understand the method. You need the layout, the two entry points and the environment. See `README.md` in this folder for the code layout and how the stages and pipelines relate.

## Layout
```
code/    run  preprocess  common/  uav_prep/  map_prep/  retrieval/  pipelines/  third_party/
models/  samf/  configA/  thermal/  torch/  minima/  dem/ (empty until the region is released)
docs/    low_alt/  (declarations, platform differences, preprocessing notes, decisions, third-party list, licences)
```
Mount points the organisers use: `/data/code` (the `code/` tree), `/data/models` (the `models/` tree), `/data/map`, `/data/preprocess`, `/data/dataset`. Everything except `/tmp` is read-only
while serving; `/data/preprocess` is writable only while `preprocess` runs. `/tmp` is in memory (8 GB) and shares the 16 GB with everything.

## Entry points
* `python3 /data/code/preprocess`   (no arguments, offline) builds the map files, log at `/data/preprocess/preprocess.log`. Needs the NVIDIA GPU.
* `python3 /data/code/run serve`    prints `READY`, then answers one `RESULT,...` line per metadata row on stdin; rows are dispatched by altitude. Details are in the docstring of `code/run`.
Make both files executable (`chmod +x`). `code/run` has a Python shebang, call it with the image's Python 3.10.

## Environment
* Python 3.10. One environment runs everything. The Jetson image is `docker/jetson/`: its Dockerfile installs and freezes torch, torchvision, numpy and OpenCV, and `docker/jetson/requirements.txt` pins every other package (exact versions, validated on the Orin NX).
* On the Jetson: PyTorch and torchvision must be NVIDIA's JetPack build (the lock's torch/torchvision lines do not apply). Please tell us EARLY if any other package has no aarch64 wheel
  (candidates to check: rasterio, pyproj, opencv-python, timm, kornia 0.6.11, pytorch-lightning, h5py).
* Offline: set `HF_HUB_OFFLINE=1`; `TORCH_HOME` is set by the code to `/data/models/torch`. Nothing is downloaded at run time.
* Settings are read from the constants file of the pipeline; paths come from `code/common/config.py` (`/data/...`).
