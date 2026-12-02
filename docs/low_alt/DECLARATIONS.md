# DECLARATIONS: public data, pretrained models, fitted constants, licences

Team 5624, UAV Visual Geo-Localisation, End-term, low-altitude pipeline (< 1000 m). Draft of 1 Dec 2026. Items marked **TO CONFIRM** have not been closed:
nothing marked that way may be treated as cleared. Markers as in the mid-term file: **shipped** (inside the container: code or models), **preparation only** (used by map preprocessing
or by our tooling before the freeze; its output may ship), **development only** (used to build or validate the method; never shipped).

## 1. Public datasets
| Item | Marker | Role | Licence / status |
|---|---|---|---|
| Copernicus DEM GLO-30 | **shipped** if a DEM is included for the released region (cropped, in the models folder under `dem/`) | height above ground for the preprocessing height gate | free licence, notice "(c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA"; downloaded before the deadline, never at run time |
| Competition map and development frames | used, not redistributed | reference map; development and fitting data | organisers' data |
| Datasets used to train the retrieval models (Boson, Thermal-UAV-Paired, SCC-Loc-real; earlier variants also AnyVisLoc) | **development only** | training of Config A (and of the models it derives from) | **TO CONFIRM**: each licence must permit non-commercial research use |
| Thermal training data of the Restormer thermal weights | **development only** | training | **TO CONFIRM**: starting weights, data and licence not stated in our records |

No imagery of the evaluation region from any source other than the organisers' map is used.

## 2. Pretrained models and weights
| Model | Marker | Origin | Licence / status |
|---|---|---|---|
| SAMF (Swin-T + DSEM + MARM + NetVLAD, `samf/samf_best_model.pth`) | **shipped** | the team's `samf` branch | **TO CONFIRM** |
| DINOv2 ViT-B/14 backbone (`torch/hub/`) | **shipped** | Meta, torch hub | **TO CONFIRM** (code Apache-2.0 per the repo; weights licence to be checked) |
| SAMF-D1: DINOv2-B/14 + DSEM + MARM + NetVLAD (`samf_d1/best_model.pth`), only for the optional `low_alt_blocks` pipeline | **shipped** only if `LOW_ALT_PIPELINE = "low_alt_blocks"` | the team's `samf-dinov2` branch (code in `code/pipelines/low_alt_blocks/samf_cfog/samf/`) | **TO CONFIRM** (same training data as the rows above, and the DINOv2 row) |
| Config A: DINOv2 + LoRA + SALAD head (`configA/ckpt_best.pth`) | **shipped** | our fine-tune of the DINOv2 backbone on the training sets above | depends on the rows above: **TO CONFIRM** |
| Restormer architecture | **shipped** (code) | Zamir et al., CVPR 2022, MIT licence (text in `licenses/`) | MIT; the licence text does not mention pretrained weights |
| Restormer thermal weights (`thermal/restormer_thermal_merged.pth`) | **shipped** | our own thermal fine-tune (validation 32.56 dB) | **TO CONFIRM**: starting weights and licence |
| MINIMA-ELoFTR (`minima/`) with EfficientLoFTR code | **shipped** | github.com/LSXI7/MINIMA and zju3dv/EfficientLoFTR | described in the code as Apache-2.0 (last Apache-2.0 commit); **TO CONFIRM** |
| MaDCoW | **shipped** (our implementation) | the paper (Zhang et al., CVPR 2025); no public code or licence was found | **TO CONFIRM** that it is entirely our own implementation |
| CFOG (channel features of oriented gradients) | **shipped** | a published method, implemented in the low-altitude pipeline code | published algorithm |

Weight paths above are relative to the models folder (`/data/models` at run time).

## 3. Constants fitted on development data (rule: allowed if declared; they stay fixed at run time)
| Constant | Fitted on | Notes |
|---|---|---|
| The 14 weights, the 14 means and spreads and the cut (0.4803) of the answer rule `frozen_R2na_x3.json` | the Mumbai development set, with a seeded 5 km start-point offset | fitted once, frozen; scored on newD1 afterwards |
| Pipeline settings in the constants file (candidate counts, CFOG margin/scale, dedupe, flat-field, matcher thresholds, 10-candidate matcher check) | chosen on development data over earlier experiments; **newD1 was also looked at while some of them were chosen** (see the experiment log) | declared as such; no per-image adaptation |
| Retrieval model weights | see section 2 | trained on the datasets above |
| `low_alt_blocks` settings (`code/pipelines/low_alt_blocks/constants.json`): 50 places, 0.4 window margin, heading +-12 deg and scale +-12 % ranges, 5 x 5 blocks, 8.5 s check budget; the answer threshold log10(50 / (1/3)) is derived from the scoring rule | chosen while the pipeline was built on Dahisar and Pokaran development frames (the window margin was set by looking at Dahisar) | only used when that pipeline is selected; declared as such |

## 4. Learned from the released map inside preprocessing (allowed)
PCA whitening of the SAMF and Config A tile embeddings (`whiten/` in the map-preprocessing output), learned from the two tile banks of the released map. With the optional `low_alt_blocks` pipeline selected, instead: PCA whitening of its SAMF-D1 and Config A tile indexes (`low_alt_blocks/index_*/whiten.npz`), learned from a seeded random 40,000 of each model's own map tiles per tile size. Nothing else is trained or fitted on the map.

## 5. Python packages
Exact versions are pinned in `docker/jetson/` (`Dockerfile` for torch, torchvision, numpy and OpenCV; `requirements.txt` for the rest; the Jetson uses NVIDIA's JetPack PyTorch build). Licences of the packages: **TO CONFIRM** (all are standard open-source libraries; not yet audited).

## 6. What we do NOT do
No network access at run time or during preprocessing; no state carried between images; no use of earlier answers or confidences; one pass over the images;
no estimation of camera boresight from the test images; ground-truth columns are never read by `code/`.
