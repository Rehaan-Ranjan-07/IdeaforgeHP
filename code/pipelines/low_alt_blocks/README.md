# low_alt_blocks: SAMF-D1 + Config A retrieval, CFOG check, block-evidence answer rule

A second pipeline for the low-altitude band (`alt < ALT_SPLIT_M`, 1000 m), ported from the research branch `visheshlowalt`
(`samf_cfog_pipeline/`). It is **off by default**: `code/run` serves `pipelines/low_alt` (the frozen pipeline) unless
`common/config.py` says `LOW_ALT_PIPELINE = "low_alt_blocks"`. The same constant decides which low-altitude map preprocessing
`code/preprocess` runs, so only the selected pipeline costs preprocessing time and storage.

```
raw thermal frame + metadata row
 -> preprocessing   Restormer -> MaDCoW (map kept) -> adaptive Wallis -> ortho at the frame's own ground pixel (h / fx), north-up
 -> retrieval       D1 and Config A each search their own whitened tile index inside the 5 km circle (9 query copies, neighbour
                    smoothing); per-tile cosines averaged; NMS 0.5 x tile -> 50 places + 25 multi-crop vote hits (tiles >= 320 m)
 -> order           a cheap CFOG pass orders the 75; the first 50 are kept
 -> check           each place: the whole frame against a map window (footprint + 0.4 x tile), headings +-12 deg x scales 0.88-1.12
 -> evidence        5 x 5 blocks matched on their own; answer when -log10 P(luck) >= log10(50 / (1/3)) = 2.18; 8.5 s check budget
 -> answer          the CFOG position of that place, else no_match
```

How each step works and where every number comes from is in the docstrings of `samf_cfog/pipeline/locate.py` and
`samf_cfog/pipeline/settings.py`. Results reported on the research branch (T4, start positions moved up to 5 km): Dahisar 500 frames
0.768, Pokaran 178 frames below 500 m 0.696. **Not yet measured here: a Jetson Orin NX run, frames between 500 and 1000 m, and
the whole-map preprocessing.**

## Files

| file | what |
|---|---|
| `__init__.py` | `load()`, called by `common.pipelines` before READY |
| `serve.py` | the serve adapter: settings with container paths, offline environment, `localize_one(image_path, meta)` |
| `prep_index.py` | the map preprocessing step `code/preprocess` runs for this pipeline |
| `constants.json` | every setting: `pipe` = the research branch's `config` output verbatim; model files; index folders |
| `samf_cfog/` | the method code from the research branch: `pipeline/` (Locator, settings, embedders, index builder), `prep/` (frame preprocessing), `ppt/` (pipeline B: geometry, CFOG, block test), `geoloc/` (A: multi-crop vote, cheap CFOG), `tirpp/` (MaDCoW), `samf/` (the SAMF-DINOv2 network), `models/dinov2-base/config.json` |

The port changed imports and paths only. Every research-layout import (`ppt`, `tirpp`, `prep`, `geoloc`, `model`, `parser`) is
qualified as `pipelines.low_alt_blocks.samf_cfog.<name>`, and the three places that put a research folder on `sys.path` are no-ops:
the high-altitude pipeline imports its own top-level `ppt` and `tirpp` in the same process, so a shared name would load the wrong
module. Config A's `torch.hub.load` names the `:main` branch so torch.hub uses the cached repo without asking github.com (the same fix as
`code/retrieval/configa_dinov2_embed.py`). Not ported: the batch driver, scoring and offset scripts (replaced by `code/run` and the kit
harness), `export_whitened.py` (its output format is written by `prep_index.py`, one tile size at a time), the SAMF-Swin embedder
(not used), `prep/overviews.py` (replaced by the VRT overviews below), notebooks, docs and research tools.

## Selecting it

Set `LOW_ALT_PIPELINE = "low_alt_blocks"` in `code/common/config.py`, then run `code/preprocess` and `code/run serve` as usual. For our own
tests, `GEOLOC_LOW_ALT_PIPELINE=low_alt_blocks` in the environment does the same without editing the file (the evaluation sets no
environment).

## Model files (under `/data/models`)

| file | size | notes |
|---|---|---|
| `samf/best_model.pth` | 599 MB (598,910,745 bytes) | SAMF-D1 checkpoint. **New**: next to, and not the same file as, `low_alt`'s `samf/samf_best_model.pth` |
| `configA/ckpt_best.pth` | 9.4 MB | shared with `pipelines/low_alt` (md5 `a3d23526d9aa10d770b64cebbe7c7162`, same as the research branch's) |
| `thermal/restormer_thermal_merged.pth` | ~100 MB | shared with `pipelines/low_alt` |
| `torch/hub/` | | DINOv2 ViT-B/14 repo and weights for Config A, shared with `pipelines/low_alt` (`TORCH_HOME`) |

The D1 backbone is built from `samf_cfog/models/dinov2-base/config.json` alone; every D1 weight comes from its checkpoint.

## Preprocessing (`code/preprocess`, GPU server)

`python -m pipelines.low_alt_blocks.prep_index` (from `code/`, run by `code/preprocess`):

0. **maps** (once): per map file a VRT `/data/preprocess/low_alt_blocks/maps/NN_<scene>/BAND.vrt` (one folder each: the index
   builder names a map by its folder) with average overviews 1/2 ... 1/64 beside it
   (`.vrt.ovr`, DEFLATE, lossless), listed in map order in `maps.json`. The research runs had the same overviews inside each map
   GeoTIFF (its `prep/overviews.py`); `/data/map` is read-only, so they live beside a VRT. Reads through it are pixel-identical (checked on
   a map crop at 2000 / 600 / 252 / 64 px and on a window). The index build and serve both read the map through these VRTs; without
   overviews every area-averaged read pulls the full 0.28 m pixels (the research measured ~76x slower reads).

Then for D1 and Config A, each step in its own process:

1. **build**: every map tile of 160 / 226 / 320 / 453 / 640 m at a step of 0.4 x size (tiles over 50 % no-data dropped), embedded at the
   model's input size (D1 252 px, 8192-d; Config A 224 px, 2304-d) -> `/data/preprocess/low_alt_blocks/raw_<model>/`. The GPU is paced
   (`gpu_duty` 0.33: after each GPU batch of 64 it rests twice as long as it worked, with 2 map-reading threads; the idea of `pipelines/high_alt/ppt/pace.py`): on the Orin NX in
   15 W mode the unpaced embedding loop reset the board. Pacing changes the time only, never an embedding; 1.0 turns it off.
2. **whiten**: per size, mean + top 1024 PCA directions from a seeded random 40,000 of the model's own tiles, cached in the raw index
   (the eigendecomposition falls back to the CPU where torch's CUDA linear algebra does not load, as in the Jetson image: same PCA,
   an eigenvector may flip sign, which changes no cosine)
3. **export**: the whitened 1024-d fp16 embeddings + each size's mean and projection -> `/data/preprocess/low_alt_blocks/index_<model>/`
   (what serve loads; the format of the branch's `export_whitened.py`), then the raw index is removed (`keep_raw: false`)

Steps 2 and 3 load one tile size at a time (`locate.Index` over a view of the raw index holding only that size), where the branch loaded
every size at once. Each size is whitened on its own (its own mean, its own seeded sample), so the result is the same; the peak memory is
one size's raw embeddings (a whole map's raw D1 index does not fit in the Orin's 16 GB).

Resumes (the small markers and lists are fsynced, so a power cut leaves no empty file behind): finished sizes are skipped, a cached whitening is reused, a complete whitened index (`whitened.json`) is skipped.
Runtime and output size for a whole released map: **not yet measured**. The research branch measured about 100 tiles per second per
model on a T4, and about 1 GB of whitened index per 489k tiles. A 100 km x 100 km map has about 4.7 million tile positions per model at
these five sizes, so expect many GPU hours; the largest size's raw D1 embeddings (160 m, about half the tiles) must fit in GPU memory
during whitening.

## Serve

Start-up loads the two whitened indexes onto the GPU (fp16), both embedders, Restormer, and opens the map through the VRTs in
`maps.json` (missing or built for other map files: the band answers no_match); then each embedder runs once
on blank images. Per frame: `Locator(img, row)` exactly as the research batch driver called it. The metadata row is translated once:
a blank number is NaN (as pandas gave it), not None. Any exception is a `no_match` (handled in `code/run`). Logs go to stderr.

## Known limits (check before selecting it)

* **Memory**: the whitened indexes live on the GPU: about 2 GB per million tiles per model, 4 GB for the two. A full
  100 km x 100 km map (~4.7 million tiles per model) would need ~19 GB, more than the Orin NX's 16 GB shared memory; maps of roughly
  the research sites' size fit.
* **Time**: the 8.5 s check budget was set for a T4; the research branch estimated about 25 s per frame on the Orin NX. Not measured.
* **Altitude**: validated below 500 m; the band now goes to 1000 m. A frame whose tile size is above the indexed 640 m answers no_match.
* **Licences**: see `docs/low_alt/DECLARATIONS.md` (the D1 checkpoint row is TO CONFIRM).
