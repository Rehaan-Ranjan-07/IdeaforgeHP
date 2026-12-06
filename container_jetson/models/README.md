Put the model files that your solution loads in this folder. The harness
mounts this folder read-only at `/data/models`. `tools/freeze.py` freezes
it with `code/` and `preprocess/` before the evaluation.

This folder is optional. Weights can also be in `code/` or in your team image.

The starter image sets `HF_HOME=/data/models/hf` and
`TORCH_HOME=/data/models/torch`. As a result, you can copy the cache
folders that you download during development into this folder without
changes.

Do not download files at run time. The evaluation runs with
`--network none`.

## Low-altitude pipeline (`low_alt` 2.0.0, read from `/data/models/low_alt/`)

The weights are not in this folder yet (not on the build machine): copy them from the p1_pipeline `models/` folder
(P1 @ 4f7a57d), same relative paths under `low_alt/`. Nothing is downloaded at run time.

| Path under `models/` | What | Needed |
|---|---|---|
| `low_alt/samf/samf_best_model.pth` | SAMF retrieval network (sha256 starts `61c7d1c3e0be47f7`, per `code/low_alt/third_party/VENDORED.md`) | yes (serve and preprocess) |
| `low_alt/samf/tad_x2_epoch13.pth` | TAD x2 upsampler | no: only with `GEOLOC_TAD` on, `constants.json` sets it off |
| `low_alt/samf_d1/D1bestmodel.pth` | SAMF-D1 retrieval network (F'', `GEOLOC_SAMF_IMPL=d1`; replaces `low_alt/samf/samf_best_model.pth` in the default mode; source `weights.tar` -> `d1/`) | yes (serve and preprocess) |
| `low_alt/configA/ckpt_best.pth` | Config A: LoRA + SALAD head on DINOv2 | yes (serve and preprocess) |
| `low_alt/torch/hub/facebookresearch_dinov2_main/` and `low_alt/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth` | DINOv2 ViT-B/14 torch-hub checkout and weights (`TORCH_HOME=<models>/low_alt/torch`, loaded from that folder with `source="local"`; `/data/models` is read-only, so the checkout must be there) | yes (serve and preprocess) |
| `low_alt/thermal/restormer_thermal_merged.pth` | Restormer thermal denoiser (F'': read through `third_party/final_prep`; camera maps are vendored); use the same file as `high_alt/weights/restormer_thermal_merged.pth`: the neuron-pruned checkpoint (92 MB, SHA-256 `3ae8c1d16c9a1230700fd13d46db67c8cc927b1fb8be06cffaaca74233d15f0d`, hidden widths stored inside the file, so no side file is needed); the unpruned original (`9ce6941ddf3208d21709c07dc0ab65a3c25d61044828df061e8af4256c2894dd`) also loads, but only one of the two should be deployed | yes (serve) |
| `low_alt/minima/repos/EfficientLoFTR/` | EfficientLoFTR code checkout at `ffd4a46` (provides `src.loftr`) | yes (serve) |
| `low_alt/minima/weights/minima/minima_eloftr.ckpt` | MINIMA ELoFTR weights | yes (serve) |
| `dem/` | Copernicus GLO-30 tiles, shared with high_alt (DEM height gate; without tiles the gate is off) | optional |

Licences and status: `code/low_alt/docs/DECLARATIONS.md`, `THIRD_PARTY.txt`.
