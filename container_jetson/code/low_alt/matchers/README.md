# Stage-2 matchers

Plug-ins for `eval/q05_stage2.py`. The interface is in `__init__.py`; copy
`TEMPLATE.py` to add one. It is the same interface as `new_pipeline`'s
`pipeline_a/matchers/`, so an adapter written for its `stage2_bench.py`
works here unchanged.

| Module | Model | Licence |
|---|---|---|
| `sift.py` | SIFT + Lowe ratio (OpenCV) | BSD, no weights. A baseline: it is expected to fail thermal → panchromatic |
| `minima_eloftr.py` | MINIMA weights on EfficientLoFTR | Apache-2.0 (EfficientLoFTR pinned at `ffd4a46`, the last Apache commit; later commits are under a "Project Registration License") |
| `minima_xoftr.py` | MINIMA XoFTR | Apache-2.0 |
| `minima_splg.py` | MINIMA SuperPoint + LightGlue | LightGlue and the MINIMA weights are Apache-2.0, **but SuperPoint is under Magic Leap's non-commercial licence** |

MASt3R was benchmarked too and is not here: it is CC BY-NC-SA 4.0
(non-commercial), and it scored well below the three above.

On `scc_thermal_altsim_v1` + the Esri map (300 dev queries, top-3 stage-1
candidates, from `new_pipeline`'s bench — **not** d1/Cartosat):

| Matcher | answered | median | ≤1σ | PS acc | gross | time/pair | peak GPU |
|---|---|---|---|---|---|---|---|
| stage-1 CFOG answer | 100% | 11.2 m | 58% | 0.09 | 84 | – | – |
| MINIMA ELoFTR | 74% | 2.2 m | **73%** | **0.72** | 1 | 0.108 s | 1.5 GB |
| MINIMA XoFTR | 70% | 2.1 m | 69% | 0.70 | 0 | 0.136 s | 2.6 GB |
| MINIMA SP+LG | 69% | 2.2 m | 69% | 0.69 | 0 | **0.044 s** | 0.9 GB |
| SIFT | 0% | – | 0% | 0.00 | 0 | 0.165 s | – |

## Environments

Each model needs its own environment: a CUDA 12.8+ PyTorch build for the
development GPU (sm_120), plus `numpy`, `opencv-python` and `rasterio` for
the harness scripts (`eval/x3_rerank.py` in the packaged pipeline; `q05_stage2.py` is in `legacy/`). Build them yourself;
the environment each matcher needs is listed below:

| Env | For | Notes |
|---|---|---|
| `minima_eloftr` | EfficientLoFTR | `kornia==0.6.11` (0.9 dropped `kornia.utils.grid`), `pytorch-lightning 2.6.6` |
| `minima_xoftr` | XoFTR | |
| `minima_splg` | SuperPoint + LightGlue | LightGlue from `MINIMA/third_party/LightGlue` |

Repos go in `$SAMF_MATCHER_REPOS` (required, no default: `MINIMA`, `EfficientLoFTR`), checkpoints in
`$SAMF_MATCHER_WEIGHTS` (required, no default: `minima/minima_eloftr.ckpt`, `minima/minima_xoftr.ckpt`,
`minima/minima_lightglue.pth`).

If a matcher's environment has no `rasterio`, cut the crops in the harness
environment first and match without it:

```bash
python q05_stage2.py direct --matcher sift --dump-crops /tmp/crops          # legacy/q05_stage2.py
<minima_eloftr env>/bin/python q05_stage2.py direct \
    --matcher minima_eloftr --crops-dir /tmp/crops
```
