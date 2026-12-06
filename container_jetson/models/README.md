Put the model files that the solution loads in this folder. The harness mounts it read-only at `/data/models`, for
`serve` and for `code/preprocess`. `tools/freeze.py` freezes it with `code/` into `solution.tar` (`preprocess/` is not
frozen: the organisers run `code/preprocess`). Every file here counts toward storage, the second tie-breaker.

Do not download files at run time: the evaluation runs with `--network none`. The image sets `HF_HOME=/data/models/hf`
and `TORCH_HOME=/data/models/torch`; low_alt points `TORCH_HOME` at `<models>/low_alt/torch` itself.

Only `high_alt/weights/` is committed. Stage the frozen folder with `tools/stage_submission.py` (it checks every file
below, with its size and SHA-256); `--check-only` verifies a models folder. Rules behind each item:
`../SUBMISSION_CHECKLIST.md`.

Sizes and SHA-256 are those of the copy used for the Pokhran end-to-end runs (6 Dec). "pinned" = the hash is written in
the code or the docs and must match; "reference" = the hash of that copy (a retrained model differs legitimately).

| Path under `models/` | What | Bytes | SHA-256 | Needed |
|---|---|---|---|---|
| `high_alt/weights/camera_maps.npz` | camera maps of the thermal preprocessing (`high_alt/image_proc`) | 597,143 | `ebedd7fc7167aeab553b56c58e48f3a7be713fcf67db3e8f32a25696983cc00f` pinned (same bytes as `code/low_alt/third_party/newprep/thermal/camera_maps.npz`) | yes (serve) |
| `high_alt/weights/restormer_thermal_merged.pth` | Restormer thermal denoiser, GDFN hidden neurons pruned (widths stored inside the file, no side file); the unpruned original `9ce6941ddf3208d21709c07dc0ab65a3c25d61044828df061e8af4256c2894dd` also loads, deploy only one | 92,293,343 | `3ae8c1d16c9a1230700fd13d46db67c8cc927b1fb8be06cffaaca74233d15f0d` pinned | yes (serve) |
| `low_alt/thermal/restormer_thermal_merged.pth` | the same Restormer for low_alt (F'': read through `third_party/final_prep`, camera maps vendored) and for B's worker | 92,293,343 | `3ae8c1d1...5f0d` pinned: byte-identical to the high_alt copy; the code reads both paths, so both are frozen (a symlink is stored as a file) | yes (serve, preprocess for B) |
| `low_alt/samf_d1/D1bestmodel.pth` | SAMF-D1 retrieval network (F'', `f2.json` `samf: d1`; source `weights.tar` -> `d1/`) | 598,910,745 | `b761b3b556a9a6bc86d6009978050096171abd906eeb4f56275b8f3e45988299` reference | yes (serve, preprocess) |
| `low_alt/configA/ckpt_best.pth` | Config A: LoRA + SALAD head on DINOv2 | 9,360,338 | `8020d54fa82ba09d3fa084ddabe4c85d8082f09c3acca5800ab39526bb995a14` reference | yes (serve, preprocess) |
| `low_alt/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth` | DINOv2 ViT-B/14 pretrained weights, the base of Config A | 346,378,731 | `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73` reference | yes (serve, preprocess) |
| `low_alt/torch/hub/facebookresearch_dinov2_main/` | DINOv2 torch-hub checkout, loaded with `torch.hub.load(<dir>, source="local")` (`/data/models` is read-only and offline, so it must be here); `hubconf.py` imports every `dinov2.hub` submodule, so keep `dinov2/` whole | 202 files | code, not pinned | yes (serve, preprocess) |
| `low_alt/minima/repos/EfficientLoFTR/` | EfficientLoFTR code checkout at `ffd4a46`, the last Apache-2.0 commit (provides `src.loftr`: `LoFTR`, `full_default_cfg`, `reparameter`) | 91 files | code, not pinned | yes (serve) |
| `low_alt/minima/weights/minima/minima_eloftr.ckpt` | MINIMA ELoFTR weights (X3 matcher) | 64,369,865 | `535dabbe4f8c89640526bcf0253b9ccf0941d268f0c9afc1084aa3dd8a26dc64` reference | yes (serve) |
| `low_alt/samf/samf_best_model.pth` | paper SAMF retrieval network (Swin-T) | 355,953,728 | `61c7d1c3e0be47f76a9c64579212e478ab6d703cbfe4d34099048eb6948229b7` pinned (prefix in `code/low_alt/third_party/VENDORED.md`) | no: only `GEOLOC_LOW_MODE=legacy`; the default F'' mode loads D1 instead |
| `low_alt/samf/tad_x2_epoch13.pth` | TAD x2 upsampler | — | — | no: only with `GEOLOC_TAD` on; `f2.json` and `constants.json` set it off |
| `dem/*.tif` | Copernicus GLO-30 tiles of the map region, shared by both pipelines (DEM height gate; without tiles the gate is off and a warning is logged). The Pokhran copy holds `Copernicus_DSM_COG_10_N26_00_E071_00_DEM.tif` (40,802,381 B) and `..._N27_00_E071_00_DEM.tif` (43,636,362 B); the released map needs its own tiles before the final freeze (`../tools/map_preprocessing/preprocess_map.py --map <map> --no-cache`) | — | — | optional |

Licences and status: `code/low_alt/docs/DECLARATIONS.md`, `THIRD_PARTY.txt`.
