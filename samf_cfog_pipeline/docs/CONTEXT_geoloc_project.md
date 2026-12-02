# Project context: UAV thermal geo-localisation (Inter IIT ideaForge) - hand-over for another Claude

Updated 2026-11-30 (merges the 2026-11-28 context with `D:\ideaforge\PIPELINE_CURRENT_AND_CHANGES.md`). **Section 3 is the CURRENT pipeline (variant `blocks_wide`).** Section 6 keeps what it replaced, for the history and for the old results.
Marks: **measured** = a result we have, **decision** = a choice we made, **open** = not verified. The user does not want numbers fitted to a dataset: every number must be **derived** (from the scoring rule, the spec or geometry) or honestly labelled **choice**, and they check claims (say when a number was chosen after seeing the data).
The user writes short informal messages, wants short direct answers, copy-paste Colab cells, and "what to send back".

---------------------------------------------------------------------------------------------------------

## 1. The task and the hard constraints
- **Task:** for each UAV thermal frame (+ metadata: altitude above the take-off point, yaw/pitch/roll, camera intrinsics, a start position) output a latitude/longitude, or "no match". A satellite map is given. The **start position can be up to 5 km off** (tests: starts moved up to 5 km, uniform over the disc, seed 0; truth is never used by the pipeline).
- **Scoring (PS points):** sigma = sqrt(8^2 + (3 x gsd)^2), gsd = max(alt,100)/fx. error <= 1 sigma **+10**, <= 2 sigma +6, <= 4 sigma +3, <= 8 sigma 0, > 8 sigma **-20**, no match 0. `ps_accuracy = points / (10 x frames)`. Answering pays only if P(right) > 2/3.
- **Deployment:** code is submitted in a **Docker image and frozen**. About **24-48 h before the final test** the organisers give the **final satellite map** (no labelled frames on it as far as we know): tiling -> embeddings -> whitening must be done on it then. Settings cannot depend on truth on that map: they must be derived, fixed in advance, or computed from the map alone.
- **Hardware target:** Jetson Orin NX 16 GB (unified memory), about 30 s per frame (preprocessing ~3-4 s, ~1.2-1.4 s per CFOG check). Config A / fusion / blocks have **not** been run on a Jetson (an old D1-only package was).
- **Dev hardware:** Colab T4 only (disk wiped on disconnect; only Drive persists; ~112 GB). No heavy local jobs. Runs write per frame to Drive and resume. A vast.ai trial (40 GB disk) was abandoned.
- **No matcher** in the pipeline (a second independent matcher was discussed, not built). Repo rule: **no AI attribution in commits**; no commits were made.

---------------------------------------------------------------------------------------------------------

## 2. Datasets used for testing
| site | what | frames | heights | maps | notes |
|---|---|---|---|---|---|
| **Dahisar** (Mumbai) | the other team's *dev* site (and development site for the retrieval models) | 500 | 100-351 m | 2 maps, 0.28 m/px | 320x256 16-bit PNG; 57 % of frames < 150 m (hardest) |
| **Pokaran** (desert) | the other team's *held-out* site ("newD1") | 309 below 1000 m; we run the **178 below 500 m** (175 in retrieval-only tests) | 101-469 m | 4 maps | same sensor |
| **Changsha** (SCC-Loc Thermal-UAV test split) | third area, different camera | 500 sampled (125 from each of 4 flights: city/village x day/night) | 205-329 m | 1 RGB map 0.3 m/px, EPSG:32649 | 1280x1024 8-bit nadir JPG **shrunk 4x to 320x256** (fx 500 px; full size made every stage 16x heavier). **Never used for any choice of the current pipeline; not yet run with it.** Independence of D1 / Config A from it is **unconfirmed** (our D1 folder is named `thermal-uav-paired`). |

Changsha conversions (`pipeline/convert_changsha.py`): map RGB -> one grey band (0 = no data, so black is lifted to 1); truth = frame lat/lon; alt = laser `rel_height`; pitch 0, roll 0, **yaw = gimbal yaw + 180** (best of 8 conventions on 9/12 frames, not fully proven); pinhole, no distortion. Moved starts: `pipeline/make_offset.py --offset-m 5000 --seed 0`.

---------------------------------------------------------------------------------------------------------

## 3. THE CURRENT PIPELINE (variant `blocks_wide`)
Run: `python -m pipeline.variants ... --variants blocks_wide` (notebook `final_pipeline_check_colab.ipynb`). The variant sets on top of the `settings.py` defaults: `answer_mode="blocks"`, `block_window="wide"`, `early_stop=()`, `rival_sigma=8`, `rival_floor_frac=0`, `crop_sigma=1`, `crop_px=1`, `log_all_crops=True` (logging only). Code: `D:\ideaforge\samf_cfog`.

### 3.1 Preprocessing (`prep/`) - unchanged
`prep_mode="madcow"`: Restormer (de-vignette/destripe/denoise) -> MaDCoW-rect (warp map kept) -> adaptive Wallis -> ortho through the inverse map at the frame's own gsd = h/fx (h = raw altitude), north-up in grid north -> square crop = the **largest tile size whose square is >= 80 % real ground** -> 1-99 % stretch -> model input px; `budget_after_prep=True`. **Measured:** neutral on Dahisar, +0.016 (noise) on Pokaran < 500 m, ~+2 s/frame. Built for our 320x256 16-bit sensor. `"current"` = the same without Restormer/MaDCoW. DEM block not used in any result.

### 3.2 Tiles (`prep/tiles.py`, `pipeline/build_index.py`) - unchanged
Square north-up tiles, sizes **160, 226, 320, 453, 640 m** (x1.41; up to 3620 m configured), **step 0.4 x size** (60 % overlap), tiles > 50 % no-data dropped, area-averaged read to the model's input px (D1 252, Config A 224). Index built around the starts in tests; the real submission must tile the whole map. Other team's tiling (`p1_export_v0570_no_tiles`): same ladder/step/drop rule; level by nearest footprint (ours: largest square >= 80 % valid).

### 3.3 Retrieval models (`pipeline/embedders.py`) - unchanged
- **D1** = SAMF-D1 (DINOv2-B/14 + SAMF + NetVLAD), 252 px, 8192-d; checkpoint `samf-colab/runs/D1/thermal-uav-paired/best_model.pth` (571 MB).
- **Config A** = other team's model: DINOv2 ViT-B/14, 224 px, LoRA r16 blocks 8-11 (qkv, proj), SALAD head (64x32 + 256 = **2304-d**); 9.4 MB `configA_ckpt_best.zip` (md5 a3d23526d9aa10d770b64cebbe7c7162; a torch file). Needs `peft`; `pip uninstall -y torchao` on Colab. **Its best epoch was picked on a Mumbai proxy gallery: Dahisar is not independent for it; Pokaran is.**
- SAMF-Swin: useless, dropped. **Fusion `avgraw`**: each model searches its own whitened index; per-tile cosines averaged on common tiles (avgraw >= avgz > rrf).
- **Whitening:** per model and tile size, mean + top `whiten_dim` PCA directions of that model's own map tiles (sample 40,000), equal weight, renormalised; cached `whiten_d<dim>.npz`. **Default 1024** (hand-picked; Test 2 below says 2048 is better for D1 / the fusion; a map-only rule is being designed, plan A).

### 3.4 Search (`pipeline/locate.py`)
9 query copies (heading -3/0/+3 deg x size 1.00/1.05/1.10, each tile keeps its best copy); neighbour smoothing (0.5 own + 0.5 mean of 8 neighbours); 5 km circle, only the tile size of the frame; **NMS 0.5 x L** (tested 0.4-0.7: keep 0.5). **No adaptive K, no cut:** the search returns **50 places** (`max_checks`); the multi-crop vote (A's, tile sizes >= 320 m: `k_vote 30`, `level_gap 2`, `vote_max_crops 9`, `vote_min_valid 0.9`) adds 25: **75 candidates**. A frame whose tile size is missing in one model's index is searched with the models that have it (`_restrict_to`; added 2026-11-28 after a Pokaran `KeyError: 905.0`; no model has it -> clean no-match).

### 3.5 Order and check
- **Order:** A's cheap CFOG pass orders all 75 by its peak (drops none; places closer than `merge_frac` 0.25 L merged); the **first 50** are kept (`pool_mult = 1`). Only the order is used.
- **Check one place** (`locate._check`, B's `ppt/dense.match_dense`): the whole flattened frame vs a map window read at the frame's own ground pixel. **Window = frame footprint (farthest valid pixel from the drone pixel x the top scale) + 0.4 x tile per side** (0.4 = the tile step = the retrieval hit radius; Dahisar: a listed place is within 0.3/0.4/0.5 L of the truth for 83/89/90 % of frames - 0.4 was set by looking at Dahisar). **Search: headings -12..+12 deg and scales 0.88..1.12** (ranges = **choice**: allowances for unknown yaw/mount error and unknown height above ground), **steps derived per frame**: `reach_px` = distance from the drone pixel to the farthest valid pixel (~205 px); turning/resizing by d moves that pixel by reach x d; the search lands within half a step of the best value; requiring that leftover <= `tol_px = 3` px (the 3 x gsd term of sigma) gives **step = 2 x 3 / reach_px** (rounded up in count; ~1.7 deg and 2.9 % for reach 205). Search type **climb**: first pass every 2nd heading at scale 1.00, then an 8-neighbour walk over (heading, scale). Result: position (E, N), CFOG score, heading, scale.
- **Time budget 8.5 s** from the end of preprocessing (hardware/Jetson-derived; timings comparable only on the same GPU). `time_budget_s` was 60 in the old Changsha run.

### 3.6 Evidence test and decision (the answer stage; `locate._block_sig`, `dense.block_agreement`)
Run once per place (cached), on the **current best place** (highest CFOG score so far), after every check:
- cut the valid part of the (turned) frame into **5 x 5 non-overlapping blocks** (a block needs >= half valid pixels; the grid is a **choice**, as in the cfog-cascade verification);
- match **every block on its own over the WHOLE map window of the check** (`block_window="wide"`);
- a block **agrees** if its best placement lands within **tol = sigma / g pixels** of the whole-frame shift (so agreement = the +10 band);
- a wrong place would put a block at a random one of its **A** placements (A = (window h - block h + 1) x (window w - block w + 1), mean over blocks), so it agrees by luck with **p0 = pi x tol^2 / A** (capped at 1; assumes uniform random placements - real scenes break this); k of n blocks by luck has probability **P = BinomialTail(k; n, p0)**, **sig = -log10 P**.
- **Answer and stop when sig >= log10(N / eps)**, **N = 50** (places to check; union bound) and **eps = 1/3** (+10 vs -20 break-even: P(right) > 2/3): threshold **2.18**, `block_c = 0` (no correction). The answer is **the CFOG position of that place as found** (no refinement, no snapping). Otherwise check the next place; at the time budget or after all places: answer the best place only if its sig passes, else **"no match"**.
- Logging (after the decision, not in `total_s`): `candidates.jsonl` `blocks` = (e, n, score, order, sig, n_agree, n_use, p0) per checked place, plus `blocks_best`. Truth never used by the pipeline.
- **No pose refinement** (`refine=False`, code kept).

---------------------------------------------------------------------------------------------------------

## 4. Results

### 4.1 Current pipeline against the frozen run (measured, Colab T4, same frames and moved starts)
| | Dahisar base | Dahisar **now** | Pokaran base | Pokaran **now** |
|---|---|---|---|---|
| ps_accuracy | **0.825** | **0.768** | **0.765** | **0.696** |
| base without refinement (computed from the refinement table: -56 / -76 points) | 0.814 | | 0.722 | |
| wrong answers (-20) | 4 | 4 | 0 | 1 |
| no match | 74 | 95 | 16 | 18 |
| median / p90 s | 7.01 / 11.01 | **4.75 / 10.88** | 7.86 / 9.59 | **5.22 / 10.17** |
| checks per frame | 5.0 | 2.4 | 4.3 | 1.5 |
| truth in listed places | 0.894 | 0.898 | 0.898 | 0.899 |
"base" = the earlier pipeline (adaptive K, B's answer rules, refinement; section 6). The user accepts a lower score than a rule set tuned on the dev site because every number now has a justification; about 61 % of the Pokaran gap is the removed refinement, most of the rest is frames < 250 m. By height (now): Dahisar 0-150 0.704, 150-250 0.782, 250-350 0.905, 350-500 0.818; Pokaran 0.625, 0.450, 0.839, 0.731 (equal to base-without-refinement above 250 m).
**Changsha has not been run with the current pipeline** (old pipeline there: 0.816, 3 wrong; see 4.2).

### 4.2 Old (frozen) pipeline, full table (D1 / Config A / D1 + Config A; adaptive K + B rules + refinement)
| site (frames) | D1 | Config A | **D1 + Config A** |
|---|---|---|---|
| Dahisar (500) | 0.699 | 0.800 | **0.825** (no match 137 -> 86 -> 74) |
| Pokaran < 500 m (178) | 0.697 | not run | **0.765** (no match 29 -> 16) |
| Changsha (500, 60 s budget, 320x256) | not run | not run | **0.816** (412 within 1 sigma, 3 wrong (km off), 82 no match; median error 3.2 m; flights: village day 0.920, night 0.944, city day 0.672, night 0.726) |
Dahisar by height (D1 -> D1+A): 0-150 m 0.551 -> 0.753; 150-250 0.721 -> 0.757; 250-350 1.000; 350-500 0.864 -> 0.932. Pokaran: 0-150 0.517 -> 0.665; 150-250 0.570 -> 0.580; 250-350 0.744 -> 0.846; 350-500 0.863. Pokaran is the only fully held-out result for Config A. Earlier: adaptive K +0.04/+0.03 (noise); refinement +0.092 on Pokaran; Sobel-5 CFOG no gain; madcow neutral. Retrieval-only (Dahisar, plain prep, adaptive hit): D1 0.672, Config A 0.806, D1+A 0.846; Swin nothing.

### 4.3 The block evidence (current pipeline; from `candidates.jsonl`, truth only for grading)
| sig of checked places | median | 90th | 99th | max |
|---|---|---|---|---|
| Dahisar wrong places (786) | 0.0 | 1.79 | 2.23 | 4.81 |
| Dahisar right places (413) | 25.1 | 46.0 | 58.0 | 62.1 |
| Pokaran wrong places (111) | 0.0 | 0.0 | 2.74 | 2.85 |
| Pokaran right places (160) | 35.6 | 51.2 | 67.7 | 68.5 |
- Right answers have sig >= 19 on Pokaran (1st percentile 19.3) and >= 3.9 on Dahisar; the best wrong place reaches 2.85 / 4.81.
- **Null calibration (Dahisar wrong places):** share with sig >= 1: 11.3 % (nominal 10 %); >= 2: 3.9 % (nominal 1 %); >= 3: 0.4 % (nominal 0.1 %): the binomial null is close at sig 1 and ~4x too light in the 2-3 tail, a shift of ~**0.6 in sig** (about 1.0 with the small block window).
- The **5 wrong answers** have sig 2.21, 2.23, 2.23, 4.53 (Dahisar), 2.23 (Pokaran): four just above 2.18 (partly a selection effect: we stop at the first place that passes).
- **95 % of Pokaran answers (152/160) came after the first check, none wrong:** the first listed place is usually within ~one tile of the truth (median 0.38 tile); CFOG ordering moves the true place into the first 3 in 94.5 % of frames (71 % in retrieval order). Development sites (see open items).

### 4.4 Why frames are refused (current pipeline)
- **Dahisar, 95 refusals:** 42 truth outside the 50 places; **43 truth in the list but never reached in 8.5 s** (ranks 6-42, after 4-10 checks); ~10 right place found but blocks did not agree (sig 0-2.2; low-contrast frames at 120-250 m); 1 check landed elsewhere.
- **Pokaran, 18:** 11 truth not in the list; 3 in the list but not reached (ranks 11-16); 3 reached but the whole-frame check landed elsewhere; 1 found with 0 of 11 blocks agreeing.
- So the **time limit is the largest avoidable cause**; the block test itself causes few.

### 4.5 A higher threshold (analysis only, not applied)
Threshold 3.0 removes 3 of 4 wrong answers on Dahisar at the cost of 3 of 401 right answers put on hold (worst case +30 points = +0.006); on Pokaran it removes the one wrong answer and loses none (+20 points). Above ~4 it loses more than it gains (Dahisar 5.0: -50 points). The null shift (~0.6) points near 2.8. `block_c` exists (default 0); **any value chosen now was chosen after seeing both sites; Changsha is the clean check.**

### 4.6 Variants tried on the way (same frames)
| variant | idea | Dahisar ps / wrong / median s | outcome |
|---|---|---|---|
| `derived` | stop when the best place is a Student-t outlier among checked places AND the 4-part crop test agrees | 0.715 / 4 / 9.43 | 129 refusals (only 4-5 comparison places). Dropped |
| `agree` | the 4-part (overlapping) crop test alone | partial run only | superseded; overlapping parts give no honest probability |
| `blocks` | block-binomial, each block searched +-1 block side | 0.740 / **13** / 4.42 | wrong places reached sig 3.5; null ~1 sig too light. Replaced |
| **`blocks_wide`** | blocks searched over the whole check window | **0.768 / 4 / 4.75** (Pokaran 0.696 / 1 / 5.22) | **current** |
| `blocks_wide_pool2` | pool 150 (100 search + 50 vote) before ordering, 50 kept | Dahisar 0.790 / 6 / 4.71; Pokaran 0.675 / 4 / 5.12 | truth-in-list up (0.898 -> 0.926, 0.899 -> 0.921), refusals down, **more wrong answers**; **not adopted, pool stays 75** (user decision) |

### 4.7 Retrieval-only tests (map tiles / retrieval, not the answer stage; measured)
- **Test 1, spectrum of the map tiles:** smooth power-law decay, **no elbow**, curves of one model close across sites. Variance explained (160 m tiles): D1 89-93 % @256, 94.5-96.6 % @512, 98.2-98.8 % @1024, 99.6-99.8 % @2048; Config A 95.3-96.8 % @256, 97.9-98.5 % @512, 99.4-99.5 % @1024, 99.97 % @2048. 99 % of the variance needs ~1,100-1,400 directions (D1), ~690-820 (Config A). Effective rank only 20-46. Gavish-Donoho rank (indicative): D1 ~2,300-2,700, Config A ~600-770. Big tile sizes have few tiles (640 m ~5,000 on Dahisar).
- **Test 2, `whiten_dim` 256/512/1024/2048 (500/500/175 frames), mean over sites, truth in list:** D1 top-8 .601/.590/.598/**.643**, top-50 .760/.758/.770/**.801**; Config A top-8 .664/.708/**.710**/.707, top-50 .849/.874/.871/**.880**; **D1+A** top-8 .776/.783/.798/**.823**, top-25 .862/.867/.879/**.895**, top-50 .891/.906/.913/**.929**, adaptive hit .881/.896/.909/**.926**. 1024 -> 2048, top-8: D1 +2.4/+4.8/+6.3 pts (Changsha/Dahisar/Pokaran); Config A -1.0/-2.8/+2.9; fusion +0.2/+3.0/+4.5. D1 best at 2048 everywhere (still rising); Config A flat 512-1024 on two sites, rising on Pokaran. Caveats: differences < ~2 pts are noise (1 frame = 0.2 pt on 500, 0.6 on 175); same dimension for both models in each fusion row (mixed dims untested); dominated by 160 m tiles; 2048 doubles the whitened index (4 KB/tile).
- **Test 3, `nms_frac` 0.4/0.5/0.6/0.7:** 0.4 = 0.5 and 0.6 = 0.7 in recall (grid distances 0.4, 0.57, 0.8 x L). At 0.5 the first 8 places hold ~0.5-0.8 (D1) / 1.0-2.0 (Config A, fusion) near-duplicates (diagonal neighbours); 0.6 removes them but **loses truth hits on every model and site** (fusion top-8 -2.2/-1.2/-2.9, top-50 -2.6/-2.4/-6.9; Config A top-50 -4.0/-6.8/-8.0). **Decision: keep 0.5.** Untested: placing each kept place at the score-weighted centroid of its cluster.

---------------------------------------------------------------------------------------------------------

## 5. Every number of the answer stage and where it comes from
| number | value | origin |
|---|---|---|
| sigma = sqrt(8^2 + (3 gsd)^2) | 8-31 m | scoring spec (`ppt.scoring.ps_sigma`) |
| agreement tolerance | sigma / g px (1 px floor) | agreeing blocks imply the +10 band |
| eps | 1/3 | break-even of +10 vs -20 (P(right) > 2/3) |
| N | 50 | places that can be checked; union bound (per-test level eps/N = 1/150) |
| p0 | pi tol^2 / A | geometry; **assumes** uniform random block placements for a wrong place (real scenes break it: null ~4x too light at sig 2-3) |
| threshold | log10(N/eps) = 2.18, `block_c` 0 | derived (+ a measured shift of ~0.6 available, not used) |
| time budget | 8.5 s after preprocessing | hardware (Jetson 30 s limit minus fixed cost) |
| heading / scale step | 2 x 3 px / reach_px | derived |
| heading range +-12 deg, scale range +-12 % | | **choice** (allowances; the spec gives no error figures); a DEM-derived scale range was tried and rejected (DEM hurt on Dahisar) |
| 5 x 5 blocks, block >= half valid | | **choice** |
| window margin 0.4 x tile | | decision, set by looking at Dahisar (hit radius = tile step) |
| pool 75 -> keep 50 | | **choice**; larger pool tested and rejected |
| NMS 0.5, merge 0.25, cheap-pass constants (margin 0.5, scale 0.5, 384 px), retrieval/vote constants (9 copies, smoothing, k_vote 30, level_gap 2), whitening 1024 / sample 40,000 | | check stage / ordering / retrieval: hand-set or from Dahisar; **not re-derived** (the user excluded the check stage and retrieval from the "no fitted numbers" audit); NMS and whitening tested above |
Stance on constants: no system is free of them; each should be **derived, flat across sites, or self-calibrating**, chosen on dev data and frozen before the held-out report. Examples of derivations already used: the answer threshold (scoring break-even), the search steps (reach geometry), agreement tolerance (sigma).

---------------------------------------------------------------------------------------------------------

## 6. What the current pipeline replaced (history; the old results in 4.2 were made with it)
| # | Old (2026-11-28) | Now | Why |
|---|---|---|---|
| 1 | Adaptive K (8 or 50, gap 0.04) | removed; 50 places, no cut | 0.04 was a hand number; "off" costs time, not accuracy |
| 2 | CFOG window margin max(60 m, 0.3 L) and a hard-coded 1.05 factor | 0.4 L, 1.05 removed | 0.4 = tile step = hit radius |
| 3 | Scales 1.00/1.04/1.08/1.12 (c2f), headings +-12 in 1.5 deg steps | scales 0.88-1.12, headings +-12, steps derived, climb | old scale list was tied to the data's height bias (Dahisar chose 1.04-1.08 because raw altitude above take-off is biased low; Changsha with laser height chose 1.00 for 88 %, i.e. clipped at the bottom; Pokaran used both edges) |
| 4 | Pose refinement (>= 300 m; 3 deg, 4 deg, 0.7, 60 m, 16 px by hand) | removed (`refine=False`; code kept) | hand constants + a fitted post-step. **Cost measured: ~0.01 on Dahisar (+56 points), ~0.043 on Pokaran (+76 points)** |
| 5 | B's answer rules (score >= 0.10, lead >= 0.03, strong 0.15/0.01, rival 4 sigma, 4-part crop test 0.5 sigma / 4 px, 3 tries) and early stop (0.15, 0.03, >= 4 checks) | block-binomial evidence test | B tuned those on Dahisar by offline replay, so not independent; the user wants derivable numbers. Old-pipeline analysis: Dahisar/Pokaran rejected estimates were 72/74 and 15/15 wrong (rules near ideal); Changsha rejected 82 of which 32 were right (city flights) |
| 6 | Early stop needed >= 4 checks | stops as soon as the evidence passes (usually 1 check) | lower latency |
The old window formula was 2 x (ext + margin), ext = farthest edge from the drone pixel x top scale x 1.05; 60 m / 0.3 L margin. Superseded.

---------------------------------------------------------------------------------------------------------

## 7. Open items and plan (rough priority)
**Answer stage / pipeline**
1. **Run the current pipeline on Changsha** (clean third site): tests the stage design and any `block_c`; the sig distribution of wrong places there shows whether the null shift is ~0.6 elsewhere too. `tools/make_derived_notebook.py` has a Changsha section (uses a 60 s budget like the old run); add `"changsha"` to `SITES`.
2. **Time-budget ceiling run** (20-30 s): 43 Dahisar frames have the truth in the list but never reach it; frames that pass still stop after 1-2 checks, so only refused frames use the extra time. Estimated gain up to ~+0.04 for ranks <= 12 (upper bound). Jetson limit 30 s total.
3. **`block_c` ~0.6** (threshold ~2.8): fewer wrong answers, a few more refusals; decide only after Changsha.
4. More candidates raised truth-in-list but not the score (wrong places rise too); a higher threshold would be needed with it.
5. Low-contrast / small frames (< 250 m): blocks fail on ~10 right places on Dahisar and 1 on Pokaran (about 15 of 25 usable blocks).
6. **Precision without refinement:** more answers are +6/+3 instead of +10 (Dahisar 17 + 3, Pokaran 41 + 24). **Analysis of the `blocks_wide` predictions (2026-11-30, measured):** the answered frames carry a systematic error (mean forward +6.4 m / right +2.9 m on Pokaran, forward -0.6 / right +3.3 m on Dahisar, standard errors < 0.7 m), and **a fitted constant does not transfer between the sites** (applying the other site's offsets: -15 / -95 points; scale-derived nadir correction: +45 / -36 points). On Pokaran the loss is concentrated in **45 answered frames with tilt > 10 deg (almost all roll-dominated, median roll 14 deg; 7 % within 1 sigma, median error 18 m, 4.1 points per frame vs 9.2 for the rest = ~228 points, 0.128 ps)**; Dahisar is fine at the same tilt (pitch-dominated). Cause unexplained (candidates: oblique edges on flat ground, height above ground, attitude timing). **Planned, built, not yet run:** read the position from the evidence blocks' own shifts: `pipeline/block_fit.py` (per-block shift s_i at block centre p_i relative to the drone pixel; estimators whole / median / plane fit s(p) = t + A p guarded by its own standard error < tol / similarity fit), variant `blocks_wide_fit` (logging only, answers unchanged), `pipeline/block_fit_eval.py` (offline grading), notebook `blockfit_colab.ipynb`. Decision rule written before the run: adopt the guarded plane fit only if it raises points on BOTH Pokaran and Dahisar without adding a wrong answer and gains on Pokaran's tilt > 10 deg frames, then confirm on Changsha. A synthetic test recovers a known gradient to 0.02 px; the real gain is unknown (a tilt error moves the nadir point with little distortion, ~1 m per degree at the frame edge).
7. Second independent matcher (e.g. MINIMA-ELoFTR on the flattened frame and a map crop, agree within sigma): discussed, not built.
8. Window reach vs truth analysis from `candidates.jsonl` (how many frames had a listed place too far for the window); scale-list edge behaviour of the new 0.88-1.12 range on Changsha.

**Final-map procedure and deployment**
A. **Whitening-dimension policy for the final map** (no truth there): per model and tile size `k` = smallest number of directions reaching ~99.5 % of the variance of that size's map tiles, with guards (floor 512, ceiling 2048, at most n_tiles/5, else a per-model fallback default; log number + reason). Fallback candidates: D1 2048, Config A 1024. Pending: exact k at 99/99.5/99.8 % from `spectrum_<site>_<model>.npz` (cell given, output not received); a **mixed-dimension fusion check** (D1 1024/2048/3072/4096 x Config A 512/1024/2048; needs the sweep script to take a dimension per model); large tile sizes (453/640 m) not covered by the sweep.
B. **Prepare step in the Docker:** tile -> embed (D1 + Config A) -> spectrum -> apply rule -> whitening -> export whitened index. Embedding ~100 tiles/s/model on a T4: a 100x100 km map is ~4.7 M tiles (without a 113 m level) = ~13 h/model (~9.6 M with it, ~27 h/model): may not fit 24-48 h unless the map is smaller / faster GPU / restricted area. Index per model: raw D1 16 KB/tile, Config A 4.6 KB, whitened 1024-d 2 KB (2048-d 4 KB): ~10 GB (1024-d) / 20 GB (2048-d) per model for 4.7 M tiles.
C. **Jetson memory:** whole-map whitened index does not fit 16 GB unified memory. Plan: spatial blocks on disk, load only the blocks of the 5 km circle (~38 MB per model for the 160 m level, ~150 MB with margin blocks); accuracy unchanged (same tiles, same global whitening); latency +0.1-0.2 s NVMe, 1-2 s slow storage on a new region. **Not built, not measured.** Then a Jetson run of the whole pipeline (Config A + fusion + madcow + blocks): not done.
D. **Tiling ideas (retrieval-only, cheap):** extra 113 m / 80 m level for low frames (a 100 m frame on our sensor sees ~160x128 m; the other team has `--fine N`); stride 0.25 for small sizes (~2.5x tiles); rectangular tiles (probably small). Frames < 150-250 m are where we lose most points.
E. **Robustness / honesty checks:** negative control (starts moved 20 km -> must be no-match/wrong); independent fresh-agent code review of a frozen snapshot with a CONSTANTS.md; ask the other team what Mumbai / Dahisar / Changsha data touched Config A (and our D1) in training or selection; D1 alone on Changsha (Config A's gain on a third area).
F. **New fine-tuned embedder (if weights arrive):** add an embedder class, rerun the retrieval-only comparison (new alone, new+Config A, new+D1, all three). Needs code + checkpoint, input size, output dim, query/tile path, training data.
G. Stale generators still using removed fields/variants: `tools/make_dahisar_places_test.py`, `tools/make_dahisar_dem_test.py`; the old `embedder_full_dahisar`, `pokaran_d1_configa`, `changsha_d1_configa` notebooks run the **default** variant, which is no longer the frozen 2026-11-28 pipeline (see the final package README).

---------------------------------------------------------------------------------------------------------

## 8. Files and how to run
- **Code:** `D:\ideaforge\samf_cfog`: `pipeline/settings.py` (`max_checks`, `pool_mult`, `check_*`, `block_grid`, `block_window`, `block_c`, `derived_eps`, `search_lists()`), `pipeline/locate.py` (`_check`, `_block_sig`, `_reach_px`, `_restrict_to`, answer branch `answer_mode == "blocks"` in `_run`), `pipelineB/ppt/dense.py` (`block_agreement`, `match_dense`), `pipeline/variants.py` (all variants), `pipeline/compare.py` (paired tables by height band), `pipeline/whiten_sweep.py` (spectrum / dimension sweep / nms), `pipeline/convert_changsha.py` (map / meta / frames), `pipeline/make_offset.py`, `pipeline/embedders.py`, `pipeline/fusion.py`, `prep/`, `pipelineB/`, `Ideaforge_HP/`, `tirpp/`, `tools/make_*.py`.
- **Code zip for Colab:** `D:\ideaforge\samf_cfog_code.zip` (142 files); rebuild with `python tools/make_notebook.py`, **re-upload to Drive `newdataet1/`** after any code change and restart the Colab session.
- **Notebooks (`D:\ideaforge`):** `final_pipeline_check_colab.ipynb` (Pokaran then Dahisar, `blocks_wide`, ~1.5-2 h; `tools/make_derived_notebook.py`), `final_pipeline_check_vast.ipynb` (vast.ai copy), `whiten_sweep_colab.ipynb` (Tests 1-3), `export_whitened_colab.ipynb`; earlier: `embedder_full_dahisar`, `pokaran_d1_configa`, `changsha_d1_configa` (old-pipeline runs), `madcow_*`, `refine_test`, `desert_full_test`.
- **Final package:** `D:\ideaforge\samf_cfog_final_package.zip` (rebuilt 2026-11-30 for the current pipeline; `scripts/final_pipeline.py` = config / check / offset / index / whiten / run / score / table; README, PIPELINE, RESULTS, DRIVE_ASSETS).
- **Drive (`MyDrive/newdataet1/`):** `samf_cfog_code.zip`, `models/configA_ckpt_best.zip`, `restormer_thermal_merged.pth`, D1 checkpoint under `MyDrive/samf-colab/runs/D1/thermal-uav-paired/`; Dahisar `dahisar/{268234931.zip, 268234921.zip, d1.zip, dahisar_meta_off5000_s0.csv, index_r5000, index_r5000_configA}`; Pokaran `{2684532111,2684532121,2684532171,268453231}.zip, d1.zip, index_r5000, index_r5000_configA_lt500, dem_pokaran/`; Changsha `changsha/{ref.tif, BAND_gray.tif, test_Thermal.json, test_Thermal_sample500.json, test_frames/, index_d1, index_configA}`; results `results/{dahisar_madcow_v1, pokaran_madcow_v1, embedder_full_dahisar_madcow, pokaran_d1_configa, final_pipeline_check/<site>/run/<variant>/{predictions.csv, candidates.jsonl}, whiten_sweep}` and `changsha/results_madcow`. Frozen baselines: `results/embedder_full_dahisar_madcow/run_d1_configa/default`, `results/pokaran_d1_configa/run/default`.
- **Local data:** `D:\ideaforge\NUDT` (SCC-Loc, only the test split + `ref.tif` used), `D:\ideaforge\changsha_test500` (the uploaded sample). Other team's export: `D:\ideaforge\p1_export_v0570_no_tiles` (their protocol: dev = Mumbai (= Dahisar), test = newD1 (= Pokaran); offsets seeded by sha256(seed:filename); ours use a numpy RNG).
- **Idea sources:** `IdeaforgeHP-TILE.zip` (tile consensus; its 4/9 count and 2-sigma tolerance are fitted, not used) and `reject_package.zip` / `FINAL_REPORT.md` (cfog-cascade: block-binomial verification with `bias_factor` 10 and sig >= 6; its spread gate derived from the scoring rule but not used).

## 9. Working notes for the next Claude
- Keep measured / decision / open separate; say when a number was chosen after seeing the data.
- Do not re-tune the answer stage on Dahisar or Pokaran (both examined); new choices go to Changsha as the held-out check.
- Latency is not the current priority (the user said take the best we can), but the 30 s Jetson limit applies at the end.
- Heavy jobs go to Colab: ready-to-run notebooks and "what to send back" (comparison tables and `candidates.jsonl` per site). Generated notebooks come from `tools/make_*.py`; beware `\n` escapes inside triple-quoted generator strings (a past edit corrupted a generator).
- The user decides; give a recommendation, not a menu; short answers, tables welcome.
