# The pipeline step by step, and where every number comes from (current pipeline = variant `blocks_wide`, 2026-11-30)

Everything is in `PipeConfig` (`code/samf_cfog/pipeline/settings.py`); `config/cfg_final.template.json` lists the values that matter, and `scripts/final_pipeline.py config` writes the real file. Truth (`lat_gtruth, lon_gtruth`) is read only by `pipeline.score` and `pipeline.compare` (and the retrieval-only test scripts, to grade), never by the pipeline. Marks: **derived** = follows from the scoring rule, the spec or geometry; **choice** = hand-set; **hardware** = set by the device.

## 1. Inputs
A raw thermal frame and its metadata row: altitude `alt` (above the take-off point), `yaw, pitch, roll`, camera `cam_fx, cam_fy, cam_cx, cam_cy` and distortion, and the start position `lat_sc, lon_sc` (the aircraft's own estimate; up to 5 km from the truth in the tests). Map: one or more GeoTIFFs (one grey band).

## 2. Steps
1. **Preprocessing** (`prep/`, `pipelineB/`, `tirpp/`). `prep_mode = "madcow"`: Restormer (de-vignette, destripe, denoise) -> MaDCoW-rect with its warp map kept -> adaptive Wallis -> ortho through the inverse map at the frame's own ground pixel gsd = h / fx (h = raw altitude), north-up in the map's grid north. The largest tile size whose square is at least 80 % real ground sets the query size. `prep_mode = "current"`: the plain flatten + 1-99 % stretch. The chain was neutral on Dahisar and +0.016 (noise) on Pokaran below 500 m, for about 2 s more per frame; it was made for 320 x 256 16-bit frames.
2. **Retrieval** (`pipeline/locate.py`, `embedders.py`, `fusion.py`). For each model in `retrieval_models`: 9 query copies (heading -3/0/+3 deg x size 1.00/1.05/1.10) embedded at the model's input size (D1 252 px, Config A 224 px), cosine against that model's **whitened** tile index of the frame's tile size inside the 5 km circle around the start, each tile keeps its best copy, neighbour smoothing (0.5 own + 0.5 mean of up to 8 grid neighbours). With two models the per-tile cosines are averaged on the tiles both indexes have (`fusion = "avgraw"`; `avgz` and `rrf` were worse). Tiles are thinned to places: going down the score list, a tile is kept only if it is more than 0.5 x the tile size from every kept tile (`nms_frac`; 0.6+ loses recall, see RESULTS). A frame whose tile size is missing in one model's index is searched with the models that have it.
3. **Places.** The search returns **50 places** (no adaptive K, no confidence cut, no gap constant); the multi-crop vote (A's, tile sizes >= 320 m; `k_vote` 30, level gap 2, 9 crops) adds 25: **75 candidates**.
4. **Order.** A's cheap CFOG pass orders the 75 by its peak (it drops none; places closer than 0.25 x tile size are merged); the **first 50** are kept (`pool_mult = 1`). Only the order is used from this pass.
5. **Check one place** (B's whole-frame CFOG, `locate._check`, `pipelineB/ppt/dense.match_dense`): the flattened frame is matched against a map window read at the frame's own ground pixel. Window = frame footprint (farthest valid pixel from the drone pixel x the top scale) + **0.4 x tile** on each side (0.4 = the tile step = the retrieval hit radius). Search over **headings -12..+12 deg and scales 0.88..1.12** (ranges: **choice**, allowances for the unknown yaw / mount error and the unknown height above ground); the **steps are derived per frame** (below); the search is a climb: first every 2nd heading at scale 1.00, then an 8-neighbour walk over (heading, scale) toward the better score. Result: position (east, north), CFOG score, heading, scale.
6. **Evidence test** on the current best place (highest CFOG score so far), run once per place (cached), after every check (`locate._block_sig`, `dense.block_agreement`):
   - cut the valid part of the (turned) frame into **5 x 5 non-overlapping blocks** (choice; a block needs >= half valid pixels);
   - match **every block on its own over the whole map window of the check**;
   - a block **agrees** if its best placement lands within **tol = sigma / g pixels** of the whole-frame shift (sigma = scoring sigma in metres, g = ground pixel; agreement means the answer is in the +10 band);
   - if the place were wrong, a block would land at a random one of its **A** placements (A = (window h - block h + 1) x (window w - block w + 1)), so it agrees by luck with p0 = pi x tol^2 / A; k of n blocks by luck has probability P = BinomialTail(k; n, p0); **sig = -log10 P**.
7. **Decision.** Answer and stop when **sig >= log10(N / eps)** with **N = 50** (places to check) and **eps = 1/3**, i.e. 2.18 (no correction added). Otherwise check the next place. At the time budget (**8.5 s from the end of preprocessing**) or after all places: answer the best place only if its sig passes, else **"no match"**.
8. **Position.** The answer is the CFOG position of that place as found: the pixel shift of the frame inside the map window x ground pixel size = metres east/north, added to the window position in the map's CRS (UTM), then converted to lat/lon with pyproj. No tile snapping, **no pose refinement** (the old refinement code was removed from this repository: its constants were hand-picked).
9. **Logging** (after the decision, not in `total_s`): `candidates.jsonl` `blocks` = (e, n, score, order, sig, n_agree, n_use, p0) per checked place. Truth is never used.

## 3. Whitening and the index
Tile index (`pipeline/build_index.py`): tiles of 160 / 226 / 320 / 453 / 640 m (frames up to 500 m use these; a frame can need 905 m: build with `--max-size 905` for such sites) at a step of 0.4 x size, tiles with > 50 % no-data dropped, embedded at the model's input size, written per size as shards (resumable). Whitening: per model and per tile size, mean + top `whiten_dim` PCA directions learned from a random sample of 40,000 of that model's own map tiles, renormalised, applied to tiles and queries; cached as `whiten_d<dim>.npz`. Nothing uses frames or truth. `whiten_dim` is 1024 by default; the retrieval sweep says 2048 is better for D1 and the fusion (see RESULTS), and a map-only rule for the final map is being designed.

## 4. Where the numbers come from
| number | value | origin |
|---|---|---|
| sigma = sqrt(8^2 + (3 gsd)^2) | 8-31 m | **derived**: the scoring spec (`ppt.scoring.ps_sigma`) |
| agreement tolerance | sigma / g px | **derived**: agreeing blocks imply the +10 band |
| eps | 1/3 | **derived**: +10 for a right answer against -20 for a wrong one break even at P(right) = 2/3 |
| N | 50 | **derived**: the number of places that can be checked; the test runs once per place, so a per-test level eps/N keeps the total below eps (union bound) |
| threshold | log10(N / eps) = 2.18 | **derived**. A measured shift of the binomial tail is about 0.6 (never applied) |
| p0 | pi tol^2 / A | **derived from geometry; assumes** uniform random placements for a wrong place - real scenes break this (the null is about 4x too light at sig 2-3) |
| heading / scale step | 2 x 3 px / reach_px | **derived**: the leftover turn or size (half a step) moves the farthest pixel by at most 3 px (the 3 x gsd term of sigma) |
| heading range +-12 deg, scale range +-12 % | | **choice** |
| 5 x 5 blocks, block >= half valid | | **choice** |
| window margin 0.4 x tile | | set by looking at Dahisar (a listed place is within 0.3 / 0.4 / 0.5 x tile of the truth for 83 / 89 / 90 % of frames) |
| pool 75 -> keep 50 | | **choice**; a larger pool (150 -> 50) raised truth-in-list but also the wrong answers; rejected |
| NMS 0.5 x tile | | tested 0.4-0.7 on three sites: 0.5 kept |
| time budget | 8.5 s | **hardware**: the 30 s Jetson Orin NX limit minus the fixed cost; timings compare only on the same GPU |
| merge 0.25, cheap-pass constants (margin 0.5, scale 0.5, 384 px), retrieval and vote constants (9 copies, smoothing, k_vote 30, level gap 2), whitening 1024 / 40,000 | | check stage / ordering / retrieval: hand-set or from Dahisar, **not re-derived** |

## 5. What was checked and what was not
Checked: the truth is read only by the scoring scripts; starts come from `lat_sc, lon_sc`; the answer stage was built without a score-tuned number; a missing tile size no longer crashes a frame.
Not done: the current pipeline on a third site (Changsha); a negative control (starts moved 20 km); a time-budget ceiling run; a Jetson run (Config A, fusion, madcow, blocks); the whitening-dimension policy for a new map; an independent code review; confirmation that D1 and Config A never saw Dahisar / Changsha beyond what the other team has said.
