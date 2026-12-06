# DECLARATIONS: public data, pretrained models, fitted constants, licences

Team 5624, UAV Visual Geo-Localisation, End-term, Pipeline 1 (frozen code/ + models/). Draft of 1 Dec 2026. Items marked **TO CONFIRM** have not been closed:
nothing marked that way may be treated as cleared. Markers as in the mid-term file: **shipped** (inside code/ or models/), **preparation only** (used by code/preprocess or
by our tooling before the freeze; its output may ship), **development only** (used to build or validate the method; never shipped).

## 1. Public datasets
| Item | Marker | Role | Licence / status |
|---|---|---|---|
| Copernicus DEM GLO-30 | **shipped** if a DEM is included for the released region (cropped, in `models/dem/`) | height above ground for the preprocessing height gate | free licence, notice "(c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA"; downloaded before the deadline, never at run time |
| Competition map and development frames | used, not redistributed | reference map; development and fitting data | organisers' data |
| Datasets used to train the retrieval models (Boson, Thermal-UAV-Paired, SCC-Loc-real; earlier variants also AnyVisLoc) | **development only** | training of Config A (and of the models it derives from) | **TO CONFIRM**: each licence must permit non-commercial research use |
| Thermal training data of the Restormer thermal weights | **development only** | training | **TO CONFIRM**: starting weights, data and licence not stated in our records |

No imagery of the evaluation region from any source other than the organisers' map is used.

## 2. Pretrained models and weights
| Model | Marker | Origin | Licence / status |
|---|---|---|---|
| SAMF (Swin-T + DSEM + MARM + NetVLAD, `models/samf/samf_best_model.pth`) | **shipped** | the team's `samf` branch | **TO CONFIRM** |
| DINOv2 ViT-B/14 backbone (`models/torch/hub/`) | **shipped** | Meta, torch hub | **TO CONFIRM** (code Apache-2.0 per the repo; weights licence to be checked) |
| Config A: DINOv2 + LoRA + SALAD head (`models/configA/ckpt_best.pth`) | **shipped** | our fine-tune of the DINOv2 backbone on the training sets above | depends on the rows above: **TO CONFIRM** |
| Restormer architecture | **shipped** (code) | Zamir et al., CVPR 2022, MIT licence (text in `licenses/`) | MIT; the licence text does not mention pretrained weights |
| Restormer thermal weights (`models/thermal/restormer_thermal_merged.pth`) | **shipped** | our own thermal fine-tune (validation 32.56 dB), neuron-pruned: 3,105 of 19,896 GDFN hidden neurons removed and repaired against the unpruned output (61.1 dB PSNR to the unpruned output on held-out frames; the pruned model was not re-scored against clean targets) | **TO CONFIRM**: starting weights and licence (the pruned file is a derivative of the same weights) |
| MINIMA-ELoFTR (`models/minima/`) with EfficientLoFTR code | **shipped** | github.com/LSXI7/MINIMA and zju3dv/EfficientLoFTR | described in the code as Apache-2.0 (last Apache-2.0 commit); **TO CONFIRM** |
| MaDCoW | **shipped** (our implementation) | the paper (Zhang et al., CVPR 2025); no public code or licence was found | **TO CONFIRM** that it is entirely our own implementation |
| CFOG (channel features of oriented gradients) | **shipped** | a published method, implemented in `geoloc/cfog.py` | published algorithm |

## 3. Constants fitted on development data (rule: allowed if declared; they stay fixed at run time)
| Constant | Fitted on | Notes |
|---|---|---|
| The 14 weights, the 14 means and spreads and the cut (0.4803) of the answer rule `rule/frozen_R2na_x3.json` | the Mumbai development set, with a seeded 5 km start-point offset | fitted once, frozen; scored on newD1 afterwards |
| Pipeline settings in `constants.json` (candidate counts, CFOG margin/scale, dedupe, flat-field, matcher thresholds, 10-candidate matcher check) | chosen on development data over earlier experiments; **newD1 was also looked at while some of them were chosen** (see the experiment log) | declared as such; no per-image adaptation |
| Retrieval model weights | see section 2 | trained on the datasets above |

## 4. Learned from the released map inside preprocessing (allowed)
PCA whitening of the SAMF and Config A tile embeddings (`preprocess/whiten/`), learned from the two tile banks of the released map. Nothing else is trained or fitted on the map.

## 5. Python packages
See `requirements/lock-x86_64-union.txt` (exact versions). Licences of the packages: **TO CONFIRM** (all are standard open-source libraries; not yet audited).

## 6. What we do NOT do
No network access at run time or during preprocessing; no state carried between images; no use of earlier answers or confidences; one pass over the images;
no estimation of camera boresight from the test images; ground-truth columns are never read by `code/`.
