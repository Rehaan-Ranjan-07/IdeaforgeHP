# DECLARATIONS — public datasets, pretrained models and licences

Team `5624`, UAV Visual Geo-Localisation, Mid-Term submission.

This file lists everything the shipped solution uses that we did not write
ourselves, with its licence, and also the things we evaluated or planned but
do not ship, so that nothing here is over-declared. Required by the Mid-Term
guidelines, section 2 (`DECLARATIONS.md`) and section 1.1 ("Data & Models").

Scope: the frozen solution is `code/` + `models/` + `preprocess/` plus the
team container image built `FROM` the organisers' base. The statements below
describe that frozen content.

How to read the status markers. Every entry says which of three things it
is, because the solution is being rewritten and a declaration that blurs the
three is worse than none:

| Marker | Meaning |
|---|---|
| **shipped** | inside `frozen/solution.tar` or the team image |
| **preparation only** | used by `code/preprocess` or by our offline tooling in the 24–48 h window after the map release; its *output* may ship, it does not |
| **development only** | used to build or validate the method; never downloaded, imported or shipped |

A dataset or model has to be declared in all three cases. Only the first
costs storage.

---

## 1. Public datasets

### 1.1 Copernicus DEM GLO-30: shipped

| | |
|---|---|
| What | Global 30 m digital elevation model, 1 x 1 degree COG tiles |
| Role | Ground height under the UAV and under each match candidate, so the camera projection uses height above ground instead of the barometric/GPS altitude |
| Where in the solution | `code/geoloc/terrain/` (`DEM`, `copernicus.py`); consumed by `code/geoloc/calibration/` through `build_frame(..., dem=...)` |
| How obtained | `scripts/fetch_dem.py --map map/ --out models/dem`: fully automatic, run once at map release on a machine with network, and never at run time (the evaluation has `--network none`, SPEC section 2) |
| Source | `https://copernicus-dem-30m.s3.amazonaws.com/<tile>/<tile>.tif` (constant in `code/geoloc/terrain/copernicus.py`) |
| Shipped as | 4 GeoTIFF tiles in `models/dem/`, 109,015,012 bytes (109.0 MB), covering the map extent plus a 5 km margin |
| Tiles | `Copernicus_DSM_COG_10_N18_00_E072_00_DEM`, `..._N18_00_E073_00_DEM`, `..._N19_00_E072_00_DEM`, `..._N19_00_E073_00_DEM` |
| Modified | No. The tiles are shipped byte-for-byte as downloaded. |

Licence / attribution, quoted verbatim from
`code/geoloc/terrain/copernicus.py`:

> "(c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018,
> provided under COPERNICUS by the European Union and ESA"

The DEM's measured contribution is in `evidence/ablation_study.csv`
(rows `dem/on` and `dem/off`).

### 1.2 Sentinel-2 L2A: development only, not implemented in this submission

| | |
|---|---|
| What | Copernicus Sentinel-2 Level-2A surface reflectance, true-colour (TCI) composite at 10 m |
| Role | Used while developing and validating the method, as an independent reference for two checks on a released map: whether it is shifted systematically against known ground, and whether relief is displaced sideways (the signature of a map that is not orthorectified). |
| Status in this submission | Neither check is implemented. There is no Sentinel-2 code path in `code/`, no Sentinel-2 step in `code/preprocess`, and no Sentinel-2 product in `preprocess/`. The mid-term map is already orthorectified (`ProcessingLevel=ORTHORECTIFIED`), so neither check would have fired; the design note's limitations section says the same and calls the hook planned but not built. Declared here because the data informed the approach, not because the submission runs on it. |
| When | During development only, on a machine with network. Never at run time: the evaluation runs `--network none` (SPEC section 2). |
| How obtained | Public AWS Cloud-Optimised GeoTIFFs, found through the Earth Search STAC API (`https://earth-search.aws.element84.com/v1/`); no account, and only the window over the map is read |
| Shipped as | Nothing. No Sentinel-2 pixel is in `models/`, in `preprocess/` or in the team image, and no number derived from one reaches an answer. |
| Licence | Free and open, Copernicus Sentinel data |

Required attribution, to be carried in this file and in the design note:

> contains modified Copernicus Sentinel data

### 1.3 Competition data (satellite map + UAV frames): used, not redistributed

The organisers' map rasters and UAV image set are used for development and
for every measurement in `evidence/`. Per the guidelines, section 3 ("Data
Handling"), they are supplied for this competition only and are not included
in the submission: no UAV image and no map file appears in
`frozen/solution.tar`, in the team image, or anywhere in the ZIP.

What *is* included, as the guidelines allow, is the derived output of
`code/preprocess` (a decimated map pyramid) inside `frozen/`.

### 1.4 Thermal and aerial imagery used to build the method: development only

None of these is downloaded, imported or shipped. They were read while
designing and sanity-checking the cross-modal descriptor (thermal against
optical, aerial against map), and the guidelines ask for the datasets we
*used*, not only the ones we redistribute.

| Dataset | Role here | Licence / terms |
|---|---|---|
| Thermal-UAV | paired LWIR / optical aerial frames, to confirm that edge orientation survives the modality change | Apache-2.0 dataset card; the optical side contains Google imagery, so none of it is redistributed |
| NASA SnowEx20 CASIE TIR | airborne thermal imagery over varied terrain | NSIDC, free; cite DOI `10.5067/J1CV749RHPCH` |
| USDA NAIP | high-resolution optical aerial imagery | public domain |
| VPAIR | aerial visual place recognition benchmark | academic use only |

### 1.5 No other public dataset

No other public imagery, no OpenStreetMap or other vector data, no
third-party training set, and no synthetic data (in particular, no
EO-to-thermal translation data or model) is used by the shipped solution.

---

## 2. Pretrained models

The shipped solution uses no pretrained model and no learned weights at all.
The matching stage is a hand-written descriptor plus an FFT correlation; it
has no parameters to train. The only learned-looking file in the repo,
`code/geoloc/calibration/camera_calib.json`, is a handful of
camera-correction constants (focal scale and boresight angles) fitted by
least squares on the development set by our own offline tool; it is our own
work, not a third-party artefact.

### 2.1 Models evaluated or planned but not shipped

Listed so the declaration is complete and so nothing is claimed that is not
there. Each is an optional fallback in `docs/port_plan.md` (PRs 13-14), off
by default and not present in `models/` in this submission:

| Model | Intended role | Licence | Status in this submission |
|---|---|---|---|
| LoFTR (outdoor checkpoint, via kornia) | point-matcher fallback, stage 1 | Apache-2.0 | not shipped, not downloaded, not imported |
| MatchAnything-ELoFTR | point-matcher fallback, stage 2 | Apache-2.0 | not shipped, not downloaded, not imported |
| DINOv2-small | alternative coarse tile retrieval | Apache-2.0 | not shipped, not downloaded, not imported |

If any of them is shipped in the Final submission, it will be added to this
table as *used*, with the weight file and its size. On the development set
the fallback rescued no frame, which is why it is off by default.


---

## 3. Container base image

| | |
|---|---|
| Base | `uav-geoloc-base:jp6-arm64`, published by the organisers |
| Identified by | `kit/base/published.json` — config digest `sha256:dbf4b41b…`, base-layer chain ID `sha256:9e762e22…` |
| Our use | `container/Dockerfile` builds the team image `FROM` it, adding only the dependencies in section 4 |
| Redistribution | We do not redistribute the base image as such. `frozen/image.tar` is our team image, which necessarily carries the base's layers; including it is required by the guidelines, section 2 |

The base supplies Python 3.10, CUDA 12.6, cuDNN 9.3.0, TensorRT 10.3.0,
torch 2.8.0, torchvision 0.23.0, numpy 1.26.4 and
opencv-contrib-python-headless 4.10.0.84. Their licences are the
organisers' to declare; we did not add or alter them. For reference, the
ones our code imports are numpy (BSD-3-Clause), OpenCV (Apache-2.0) and
torch (BSD-3-Clause).

No TensorRT engine or `.plan` file is shipped. Nothing is downloaded at run
time.

---

## 4. Python packages added on top of the base image

Exactly the pins in `container/requirements.txt`, nothing else. Versions below
are the pins; the licences were read from each installed distribution's own
metadata in the pinned environment, not from memory.

| Package | Version | Licence | Why it is needed |
|---|---|---|---|
| `rasterio` | 1.4.4 | BSD-3-Clause | reads the map GeoTIFF windows and the DEM tiles (`code/geoloc/mapref/`, `code/geoloc/terrain/`) |
| `pyproj` | 3.7.1 | MIT | map CRS and the local north/east metric frame (`code/geoloc/mapref/`) |
| `scipy` | 1.15.3 | BSD-3-Clause | CPU FFT path of the dense correlation (`code/geoloc/dense/`); the GPU path uses the base image's torch |
| `affine` | 3.0.1 | BSD-3-Clause | rasterio dependency (affine transforms) |
| `attrs` | 26.1.0 | MIT | rasterio dependency |
| `certifi` | 2026.10.23 | MPL-2.0 | rasterio dependency (CA bundle; unused offline) |
| `click` | 8.5.1 | BSD-3-Clause | rasterio CLI dependency |
| `click-plugins` | 1.1.1.2 | BSD-3-Clause (New BSD) | rasterio CLI dependency |
| `cligj` | 0.7.2 | BSD-3-Clause | rasterio CLI dependency |
| `pyparsing` | 3.3.3 | MIT | rasterio dependency |

Bundled inside those wheels, and therefore also distributed in the team
image:

| Bundled component | Comes with | Licence |
|---|---|---|
| GDAL (+ PROJ, GEOS, libtiff, libgeotiff, zlib and friends) | `rasterio` manylinux wheel | GDAL: MIT/X11-style; PROJ: MIT/X11; GEOS: LGPL-2.1; libtiff: libtiff (BSD-like); zlib: zlib |
| PROJ and its EPSG dataset | `pyproj` wheel | PROJ: MIT/X11; EPSG dataset: EPSG terms of use (attribution to IOGP) |
| OpenBLAS | `scipy` wheel | BSD-3-Clause |

System packages added by `container/Dockerfile` with apt, from the Ubuntu
22.04 archive, because the torch and torchvision wheels load them:
`libopenblas0` (BSD-3-Clause), `libgomp1` (GPL-3.0 with the GCC Runtime
Library Exception), `libjpeg-turbo8` (IJG / BSD-3-Clause / zlib),
`libpng16-16` (PNG Reference Library licence).

`PIP_CONSTRAINT` in the base pins torch, torchvision and numpy, so none of
the above can replace them.

---

## 5. Published methods and algorithms

### 5.1 CFOG — channel features of oriented gradients

The reference is Y. Ye, L. Bruzzone, J. Shan, F. Bovolo, Q. Zhu, "Fast and
Robust Matching for Multimodal Remote Sensing Image Registration", *IEEE
Transactions on Geoscience and Remote Sensing*, 2019.

What we ship is an independent implementation written from the method
description, in `code/geoloc/dense/cfog.py` (about 30 lines of numpy and
OpenCV). No code, no data and no weights were taken from the authors or from
any third-party CFOG package. Our implementation differs in details:
unsigned orientations, a mask-aware 1-99 percentile contrast stretch, and a
wrapping 3-tap smoothing across the orientation channels.

The CFOG method is covered by US 11,244,197 B2, which we declare for
completeness. Use inside a research competition is fine; any commercial use
beyond the competition would need to be cleared with the patent holder.

### 5.2 Everything else is standard, unencumbered mathematics

Pinhole and Brown-Conrady lens models, aerospace ZYX rotations,
phase/normalised cross-correlation by FFT, the haversine distance, and
WGS84/UTM conversions through PROJ. No licence obligations beyond the
packages in section 4.

---

## 6. Summary of obligations we carry

1. Attribute the Copernicus DEM exactly as quoted in section 1.1, in this
   file and in the design note.
2. Attribute Sentinel-2 as "contains modified Copernicus Sentinel data"
   (section 1.2) wherever the map-georeference check is described.
3. Cite the SnowEx20 CASIE TIR DOI if any figure derived from it is shown
   (section 1.4), and do not redistribute Thermal-UAV or VPAIR.
4. Keep the BSD/MIT/Apache notices that ship inside the wheels in the team
   image (they are installed in `dist-info` and are not stripped).
5. Keep `certifi`'s MPL-2.0 source offer satisfied — the wheel is
   unmodified and publicly available at the pinned version.
6. Do not redistribute the organisers' map or UAV images (section 1.3).
7. Note the CFOG patent (section 5.1) in any use beyond this competition.
8. Keep `--public-datasets` on the freeze in step with section 1: the
   string in `freeze.json` is a declaration too, and at the last freeze it
   said only "Copernicus DEM GLO-30".
