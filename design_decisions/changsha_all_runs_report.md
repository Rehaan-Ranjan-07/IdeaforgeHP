# Changsha: detailed report of all runs (and the logs that go with it)

Compiled 28 Nov 2026 from the folder `ideaforge_sobel5_top4_youdenStat/`. Scores are points / (10 x frames); sigma = sqrt(8^2 + (3 GSD)^2), GSD = max(alt,100)/fx (fx = 500.27 px here); points <=1s +10, <=2s +6, <=4s +3, <=8s 0, >8s -20 ("wrong"), refused 0 (assumed). Right = error <= 2 sigma, wrong = > 8 sigma. relgap = (s1 - s2)/s1 of the two best coarse CFOG scores; the rule refuses a frame when relgap <= the threshold.

## 1. The runs covered

| # | Run | Frames | Pipeline settings | Where the logs are (inside this pack) |
|---|---|---|---|---|
| A | **Run of 28 Nov** (the main one) | 360 (60 each at 700, 900, 1200, 1500, 1700, 2000 m) | sobel5, top 4, relgap, no DEM; flags `--edge-ksize 5 --topk 4 --reject relgap --reject-thr 0.227 --height-temps none --area-radius 5000` | `run_logs/changsha_360_sobel5_top4_relgap/` |
| A1-A4 | Subsets of run A, thresholds applied offline | 326 (no city5 night), 300 (no 900 m), 266 (neither) | same logs, no re-run | `run_logs/changsha_360_sobel5_top4_relgap/excluding_*` |
| B | Earlier run of this folder | 240 (700, 900, 1200, 1500 m) | sobel5, top 4, relgap 0.227, no DEM | `logs/changsha_lt1700_this_folder/` |
| C | Tile-consensus experiment on run B's frames | 240 | tile votes of 3x3 tiles | `logs/tile_consensus/chs240_*` |
| D | Older packages: base CFOG, sobel5, grad1.5 (16 candidates, fine-score winner) | 360 | RAW CFOG settings and two edge variants, no DEM | `run_logs/changsha_360_base_sobel5_grad1.5_older_runs/` |

## 2. Data and setup
- **Frames:** synthetic high-altitude views of Changsha rendered from one orthophoto (SCC), 320 x 256 px, exactly nadir (pitch and roll are 0 in every row), no lens distortion, exact heights, fx = 500.27 px. 12 places, 20 sequences. On the machine they are in `/home/aero/cfog_scc/scc_eval/frames320/` (the images are not in this pack, only logs and tables).
- **Map:** `ref-007_0p6m.tif`, 0.6 m/px, EPSG:32649, 20480 x 13885 px (`/home/aero/cfog_scc_run/map/`).
- **Test set:** `data/test_sets/changsha_360_disc5km.csv`. The start point is the truth moved a random distance within a 5 km disc (median about 3.5 km); search +-5 km, so the truth is always inside the search area.
- **No DEM:** the metadata has no ground level (`alt_takeoff_pt_dem` is empty in all 360 rows) and the views are rendered at exact height above a flat ground, so `alt` is already the height above ground; the pipeline therefore runs without `--dem`.
- **Environment of run A:** `/home/aero/cfog/ideaforge_pipeline_v2_2026-11-10/ideaforge_pipeline/.venv` (numpy 2.4.6, opencv 5.0.0.93, torch 2.14.1+cu126), RTX 2080 Ti, `KMP_DUPLICATE_LIB_OK=TRUE`, code of `ideaforge_sobel5_top4_youdenStat/code` unchanged. The map had no pre-shrunk copies, so the coarse window was read from the full map (speed only).

## 3. The Changsha run of 28 Nov 2026 (360 frames) and its subsets

**Run.** Flags `--edge-ksize 5 --topk 4 --reject relgap --reject-thr 0.227 --height-temps none --area-radius 5000`, no DEM, the folder's 360-frame test set (identical to the one on disk), 60 frames at each of 700, 900, 1200, 1500, 1700 and 2000 m, start points uniform on a 5 km disc, search ±5 km, 0.6 m map `ref-007_0p6m.tif` (no pre-shrunk copies, so the coarse window is read from the full map; speed only), frames from `/home/aero/cfog_scc/scc_eval/frames320`. All 360 frames completed (257 answered, 103 refused at 0.227, none failed); median 1.4 s per frame. Results: `run_logs/changsha_360_sobel5_top4_relgap/` (`pred.csv`, `run.log`, `evaluation_0.227/`, `relgap_0.197/CHANGSHA_TABLES_0.197.md`).

**Headline** (relgap ≤ 0.227): answering every frame **−0.006** (116 wrong, 233 right); with the rule **0.377**, 103 refused (78 wrong, 17 right, 8 in between), **38 wrong still answered**. Right share of answered frames 64.7% → 84.0%. AUC right vs wrong 0.895; Youden on this run J = 0.617 at relgap 0.359 (in-sample); best possible from the current answers 0.638.

**Sigma table at relgap ≤ 0.197** (% of frames per altitude row; refused frames in no σ column):

| Height (frames) | ≤1σ | 1–2σ | 2–4σ | 4–8σ | >8σ wrong | Refused | Within 2σ | Median error | Score |
|---|---|---|---|---|---|---|---|---|---|
| 700 m (60) | 55.0 | 5.0 | 0.0 | 0.0 | 8.3 | 31.7 (19) | 60.0 | 4.1 m | 0.413 |
| 900 m (60) | 33.3 | 3.3 | 1.7 | 0.0 | 16.7 | 45.0 (27) | 36.7 | 6.7 m | 0.025 |
| 1200 m (60) | 66.7 | 3.3 | 3.3 | 0.0 | 15.0 | 11.7 (7) | 70.0 | 4.7 m | 0.397 |
| 1500 m (60) | 61.7 | 1.7 | 0.0 | 0.0 | 21.7 | 15.0 (9) | 63.3 | 6.8 m | 0.193 |
| 1700 m (60) | 43.3 | 0.0 | 0.0 | 0.0 | 0.0 | 56.7 (34) | 43.3 | 3.6 m | 0.433 |
| 2000 m (60) | 83.3 | 8.3 | 0.0 | 0.0 | 3.3 | 5.0 (3) | 91.7 | 6.4 m | 0.817 |
| **ALL (360)** | **57.2** | **3.6** | **0.8** | **0.0** | **10.8** | **27.5 (99)** | **60.8** | **5.0 m** | **0.380** |

At 0.227: ALL 56.4 / 3.6 / 0.8 / 0.0 / 10.6 wrong, refused 28.6% (103), score 0.377, 38 wrong answered. Answering every frame: ALL 60.6 / 4.2 / 2.5 / 0.6 / 32.2 wrong, score −0.006; score by altitude 0.238, −0.517, 0.163, −0.040, −0.600, 0.717 at 700, 900, 1200, 1500, 1700, 2000 m (900 m and 1700 m are the worst: 48% and 53% wrong).

**Refusal table (2×2):**

| | 0.197: Refused | 0.197: Answered | 0.227: Refused | 0.227: Answered | Total |
|---|---|---|---|---|---|
| Right (≤ 2σ) | 14 | 219 | 17 | 216 | 233 |
| Wrong (> 8σ) | 77 | 39 | 78 | 38 | 116 |
| In between (2–8σ) | 8 | 3 | 8 | 3 | 11 |
| Total | 99 | 261 | 103 | 257 | 360 |

Wrong frames caught: 66.4% at 0.197, 67.2% at 0.227. Right frames refused: 6.0% and 7.3%.

**Without the 1700 m night sequence** (`train_changsha_city5_300_ortho_night`, 34 frames; 326 frames left): score at 0.197 / 0.227 / answer all = 0.419 / 0.416 / 0.183, wrong answered 39 / 38 / 84. This one sequence is the 1700 m row: 32 of its 34 frames are wrong when every frame is answered, and the rule refuses all 34 at 0.197 (so it adds the 0.433 score of that row only by refusing). It is also why the 1700 m "wrong" column is 0.0 under the rule.

**Threshold sweep (score):**

| t | 0 | 0.05 | 0.10 | 0.15 | 0.197 | 0.227 | 0.25 | 0.30 | 0.35 | 0.40 | 0.50 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Changsha 360 | −0.006 | 0.216 | 0.324 | 0.381 | 0.380 | 0.377 | 0.381 | 0.364 | 0.378 | 0.368 | 0.261 |

The score is flat at 0.36–0.38 from 0.15 to 0.40: the threshold changes nothing here either.

**Bootstrap of Youden's threshold** (1000 resamples; full-sample optimum 0.3591, J = 0.617; 20 sequences as clusters, a proper cluster unit here because the metadata has a sequence ID):

| Resampling | median | 95% interval | Contains 0.227? | Share t* ≥ 0.227 | OOB score at own t* / at 0.227 |
|---|---|---|---|---|---|
| frames | 0.315 | 0.138 – 0.394 | **yes** | 64.4% | 0.365 / 0.378 |
| sequences | 0.319 | 0.155 – 0.418 | **yes** | 60.4% | 0.362 / 0.377 |

Out of bag, 0.227 scores as well as or better than each resample's own optimum (0.378 vs 0.365), so on Changsha 0.227 is supported while 0.197 is slightly below the optimum of 0.36 — the opposite direction from Rajasthan (optimum about 0.197).

**Where the points are lost at 0.197:** best possible from the current answers 0.638; now 0.380; gap 0.258 = 39 confident wrong answers that were answered (−0.217) and 22 right/in-between frames refused (about −0.04). 32 of the 116 wrong frames have relgap above 0.30, so the rule cannot catch them. As in the earlier 240-frame Changsha run (section 5), the problem is the winner choice (the coarse-rank winner picks a look-alike on Changsha), not the threshold.

### 3.1 Changsha without the city5 night sequence (326 of 360 frames)

The 34 frames of `train_changsha_city5_300_ortho_night` (all at 1700 m, 32 of them wrong when every frame is answered) were removed and everything above recomputed from the same logs (`run_logs/changsha_360_sobel5_top4_relgap/excluding_city5_night/`, `CHANGSHA_326_TABLES.md`, script `chs_326_table.py`).

| | Answer every frame | relgap ≤ 0.227 | relgap ≤ 0.197 |
|---|---|---|---|
| Score | 0.183 | 0.416 | **0.419** |
| Wrong answered | 84 | 38 | 39 |
| Refused | 0 | 69 | 65 |
| Points | 597 | 1357 | 1367 |

Sigma table at 0.197 (% of frames per altitude row; refused frames in no σ column):

| Height (frames) | ≤1σ | 1–2σ | 2–4σ | 4–8σ | >8σ wrong | Refused | Within 2σ | Median error | Score |
|---|---|---|---|---|---|---|---|---|---|
| 700 m (60) | 55.0 | 5.0 | 0.0 | 0.0 | 8.3 | 31.7 (19) | 60.0 | 4.1 m | 0.413 |
| 900 m (60) | 33.3 | 3.3 | 1.7 | 0.0 | 16.7 | 45.0 (27) | 36.7 | 6.7 m | 0.025 |
| 1200 m (60) | 66.7 | 3.3 | 3.3 | 0.0 | 15.0 | 11.7 (7) | 70.0 | 4.7 m | 0.397 |
| 1500 m (60) | 61.7 | 1.7 | 0.0 | 0.0 | 21.7 | 15.0 (9) | 63.3 | 6.8 m | 0.193 |
| 1700 m (26) | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 (0) | 100.0 | 3.6 m | 1.000 |
| 2000 m (60) | 83.3 | 8.3 | 0.0 | 0.0 | 3.3 | 5.0 (3) | 91.7 | 6.4 m | 0.817 |
| **ALL (326)** | **63.2** | **4.0** | **0.9** | **0.0** | **12.0** | **19.9 (65)** | **67.2** | **5.0 m** | **0.419** |

The rows other than 1700 m are unchanged from the 360-frame table, because the removed sequence only touched 1700 m; with it gone the 1700 m row is perfect (all 26 remaining frames within 1σ, none refused) and the rule has no wrong answers left to catch there. At 0.227: ALL 62.3 / 4.0 / 0.9 / 0.0 / 11.7 wrong, refused 21.2% (69), score 0.416. Answering every frame: ALL 66.3 / 4.6 / 2.8 / 0.6 / 25.8 wrong, score 0.183.

Refusal table (2×2):

| | 0.197: Refused | 0.197: Answered | 0.227: Refused | 0.227: Answered | Total |
|---|---|---|---|---|---|
| Right (≤ 2σ) | 12 | 219 | 15 | 216 | 231 |
| Wrong (> 8σ) | 45 | 39 | 46 | 38 | 84 |
| In between (2–8σ) | 8 | 3 | 8 | 3 | 11 |
| Total | 65 | 261 | 69 | 257 | 326 |

Wrong frames caught: 53.6% at 0.197, 54.8% at 0.227 (it was 66–67% with the night sequence, because that sequence was refused almost entirely). Right frames refused: 5.2% and 6.5%. Frames per outcome (answer all → 0.227 → 0.197): ≤1σ 216 → 203 → 206; 1–2σ 15 → 13 → 13; 2–4σ 9 → 3 → 3; 4–8σ 2 → 0 → 0; wrong 84 → 38 → 39; refused 0 → 69 → 65.

Threshold sweep (score): t = 0 → 0.183, 0.05 → 0.310, 0.10 → 0.382, 0.15 → 0.421, 0.197 → 0.419, 0.227 → 0.416, 0.25 → 0.421, 0.30 → 0.402, 0.35 → 0.417, 0.40 → 0.406, 0.50 → 0.288. Flat at 0.40–0.42 from 0.15 to 0.40.

Bootstrap of Youden's threshold (1000 resamples; full-sample optimum 0.359, J = 0.562; score 0.416 at 0.227 and 0.433 at 0.359; 19 sequences):

| Resampling | median | 95% interval | Contains 0.227? | Share t* ≥ 0.227 | OOB score at own t* / at 0.227 |
|---|---|---|---|---|---|
| frames | 0.359 | 0.188 – 0.421 | **yes** | 95.8% | 0.400 / 0.419 |
| sequences | 0.359 | 0.154 – 0.420 | **yes** | 86.2% | 0.393 / 0.415 |

AUC right vs wrong 0.863 (0.895 with the night sequence). Best possible from the current answers 0.698; now 0.419; the 0.279 gap is 39 confident wrong answers still submitted (0.239) and 20 right or in-between frames refused. 32 of the 84 wrong frames have relgap above 0.30. So removing the night sequence raises the scores (0.380 → 0.419 at 0.197) but does not change the picture: the threshold is not what limits Changsha, the confident wrong answers are. 0.227 sits inside the bootstrap interval, and the optimum (about 0.36) is higher than on Rajasthan (about 0.20).

### 3.2 Changsha without the 900 m band

The 900 m band (60 frames, 48% wrong when every frame is answered, score −0.517) was removed on request, because it gives bad results. Two subsets, recomputed from the same logs (`run_logs/changsha_360_sobel5_top4_relgap/excluding_900m/`, files `CHANGSHA_266_no900_no_night_TABLES.md` and `CHANGSHA_300_no900_only_TABLES.md`, script `chs_no900_table.py`):
- **266 frames:** 900 m band and the city5 night sequence both removed (the 326-frame set of section 3.1 minus 900 m).
- **300 frames:** only the 900 m band removed (night sequence kept).

Removing the weakest band selects the data by outcome, so these numbers describe an easier subset, not the dataset; the full-run numbers (sections 3 and 3.1) remain the honest ones.

| | Answer every frame | relgap ≤ 0.227 | relgap ≤ 0.197 | Best possible |
|---|---|---|---|---|
| 360 frames (all) | −0.006 | 0.377 | 0.380 | 0.638 |
| 326 (no night sequence) | 0.183 | 0.416 | 0.419 | 0.698 |
| 300 (no 900 m) | 0.096 | 0.454 | 0.451 | 0.676 |
| **266 (no 900 m, no night sequence)** | **0.341** | **0.512** | **0.508** | **0.755** |

Wrong answered (answer all / 0.227 / 0.197), refused at 0.227 / 0.197: 266 frames 55 / 28 / 29, 40 / 38; 300 frames 87 / 28 / 29, 74 / 72.

Sigma table at 0.197, 266 frames (% of frames per altitude row; refused frames in no σ column):

| Height (frames) | ≤1σ | 1–2σ | 2–4σ | 4–8σ | >8σ wrong | Refused | Within 2σ | Median error | Score |
|---|---|---|---|---|---|---|---|---|---|
| 700 m (60) | 55.0 | 5.0 | 0.0 | 0.0 | 8.3 | 31.7 (19) | 60.0 | 4.1 m | 0.413 |
| 1200 m (60) | 66.7 | 3.3 | 3.3 | 0.0 | 15.0 | 11.7 (7) | 70.0 | 4.7 m | 0.397 |
| 1500 m (60) | 61.7 | 1.7 | 0.0 | 0.0 | 21.7 | 15.0 (9) | 63.3 | 6.8 m | 0.193 |
| 1700 m (26) | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 (0) | 100.0 | 3.6 m | 1.000 |
| 2000 m (60) | 83.3 | 8.3 | 0.0 | 0.0 | 3.3 | 5.0 (3) | 91.7 | 6.4 m | 0.817 |
| **ALL (266)** | **69.9** | **4.1** | **0.8** | **0.0** | **10.9** | **14.3 (38)** | **74.1** | **4.8 m** | **0.508** |

At 0.227, ALL (266): 69.5 / 4.1 / 0.8 / 0.0 / 10.5 wrong, refused 15.0% (40), score 0.512. Answering every frame, ALL (266): 72.2 / 4.5 / 1.9 / 0.8 / 20.7 wrong, score 0.341. The same table for the 300-frame set at 0.197 has the 1700 m row at 43.3 / 0.0 / 0.0 / 0.0 / 0.0 wrong, refused 56.7% (34), score 0.433, and ALL (300) 62.0 / 3.7 / 0.7 / 0.0 / 9.7 wrong, refused 24.0% (72), within 2σ 65.7%, score 0.451.

Refusal tables (2×2), counts of frames:

| | 266: 0.197 refused / answered | 266: 0.227 refused / answered | 300: 0.197 refused / answered | 300: 0.227 refused / answered |
|---|---|---|---|---|
| Right (≤ 2σ) | 7 / 197 (of 204) | 8 / 196 | 9 / 197 (of 206) | 10 / 196 |
| Wrong (> 8σ) | 26 / 29 (of 55) | 27 / 28 | 58 / 29 (of 87) | 59 / 28 |
| In between | 5 / 2 (of 7) | 5 / 2 | 5 / 2 (of 7) | 5 / 2 |

Wrong frames caught at 0.197 / 0.227: 266 frames 47.3% / 49.1%; 300 frames 66.7% / 67.8%. Right frames refused: 266 frames 3.4% / 3.9%; 300 frames 4.4% / 4.9%.

Threshold sweep (score at t = 0, 0.05, 0.10, 0.15, 0.197, 0.227, 0.25, 0.30, 0.35, 0.40, 0.50):
- 266 frames: 0.341, 0.422, 0.489, 0.512, 0.508, 0.512, 0.525, 0.495, 0.509, 0.466, 0.334.
- 300 frames: 0.096, 0.297, 0.407, 0.454, 0.451, 0.454, 0.465, 0.439, 0.452, 0.413, 0.296.

Both are flat at 0.45–0.53 (266) and 0.44–0.47 (300) from 0.15 to 0.35; 0.227 is as good as 0.197 here (+0.004 and +0.003 for 0.227 over 0.197, the opposite sign from Rajasthan).

Bootstrap of Youden's threshold (1000 resamples):

| Subset | Full-sample optimum (J) | Resampling | Median | 95% interval | Contains 0.227? | Share t* ≥ 0.227 | OOB score at own t* / at 0.227 |
|---|---|---|---|---|---|---|---|
| 266 frames (13 sequences) | 0.348 (0.547) | frames | 0.349 | 0.251 – 0.422 | **no** (below the interval) | 99.0% | 0.467 / 0.509 |
| | | sequences | 0.348 | 0.202 – 0.420 | yes | 95.0% | 0.480 / 0.522 |
| 300 frames (14 sequences) | 0.251 (0.650) | frames | 0.315 | 0.155 – 0.415 | yes | 85.1% | 0.432 / 0.452 |
| | | sequences | 0.319 | 0.155 – 0.420 | yes | 78.5% | 0.432 / 0.459 |

AUC right vs wrong: 0.851 (266 frames), 0.899 (300 frames). Best possible from the current answers: 0.755 (266), 0.676 (300). At 0.197 the gap to best possible is 0.246 on 266 frames (29 confident wrong answers, 0.218, plus 12 right or in-between frames refused) and 0.225 on 300 frames (29 wrong answered, 0.193, plus right or in-between frames refused); 24 of the 55 wrong frames (266) have relgap above 0.30.

Reading: removing 900 m (and the night sequence) raises every score, the best being 0.512 at 0.227 on 266 frames, but the conclusion is unchanged. The threshold is flat, 29 confident wrong answers still get through at 0.197 (28 at 0.227), and the optimum moves with the subset (0.25–0.35 here, about 0.20 on Rajasthan). On the 266-frame subset the Youden optimum is above 0.227 in 99% of frame resamples, so on Changsha 0.227 is, if anything, slightly low, while on Rajasthan it is slightly high. This is another sign that no single threshold is best across datasets.

**Why no `--dem`:** the Changsha views are synthetic, rendered from one orthophoto at exact heights (700, 900, 1200, 1500, 1700, 2000 m), exactly nadir (pitch and roll are 0 in every row), with no lens distortion. The metadata has no ground-level data: `alt_takeoff_pt_dem` is empty in all 360 rows. Without a DEM the pipeline uses `alt` as the height above ground, which is correct for these frames; a DEM would add nothing and, with the take-off height missing, would substitute the median DEM of the search area.

**Earlier Changsha run of this folder** (sobel5, top 4, relgap ≤ 0.227, 240 frames at 700–1500 m, `run_logs/changsha_lt1700_this_folder/`; from `design_decisions/rule_0227_500_2000m_report.md`): answering every frame −7.3% (82 wrong); with the rule 24.0% (576 points), 67 refused, **37 wrong still answered**, 45 of 82 wrong frames caught (54.9%), 15 of 147 right frames refused (10.2%). AUC 0.821; Youden threshold 0.160 on that run. The cause was the winner choice (coarse-rank winner tuned on Rajasthan picks a look-alike on Changsha: truth in the top 4 on 217 of 240 frames, but 82 wrong), not the threshold.


## 4. The 900 m frames, inspected

`run_logs/changsha_360_sobel5_top4_relgap/frames_900m/` holds two contact sheets of the 60 frames at 900 m (`sheet_1.png`, `sheet_2.png`; border colour = outcome at relgap <= 0.197; contrast stretched for viewing only) and `frames_900m_index.csv` (file name, sequence, outcome, error in sigma, relgap, valid fraction).

| Sequence | OK (right, answered) | Wrong, answered | In between | Refused, was right | Refused, was wrong |
|---|---|---|---|---|---|
| city2_day | 10 | 1 | 0 | 1 | 1 |
| city2_night | 5 | 1 | 0 | 1 | 4 |
| village2_day | 3 | 6 | 0 | 0 | 2 |
| village2_day&fog | 3 | 2 | 1 | 1 | 2 |
| village2_night | 1 | 0 | 0 | 0 | 0 |
| village2_night&fog | 0 | 0 | 3 | 2 | 10 |
| **All 60** | **22** | **10** | **4** | **5** | **19** |

- **Wrong answered (10):** relgap 0.25-0.47, so the rule lets them through. Six are `village2_day`, dense rural scenes with many near-identical fields and roofs; two are `village2_day&fog`; one each in `city2_day` and `city2_night`.
- **Refused (24):** 10 of the 19 refused-and-wrong frames are `village2_night&fog` (flat, low-contrast fields and paths, relgap 0.01-0.19); `village2_night&fog` has no correctly answered frame at 900 m. Two `village2_day&fog` frames show only a tiny square of image (relgap 0.00 and 0.02). Four `city2_night` frames show repeating building blocks (relgap 0.01-0.12).
- **Valid image area does not explain the failures.** Median valid fraction: OK 0.83, wrong answered 0.96, refused-was-wrong 0.84. Only 6 of the 60 frames have a valid fraction below 0.4 (3 refused-was-wrong, 2 OK, 1 refused-was-right). The weak 900 m result comes from repetitive or low-contrast scenes.

## 5. Earlier run of this folder: run B (240 frames, 700-1500 m)

Sobel5, top 4, relgap <= 0.227, no DEM (from `design_decisions/rule_0227_500_2000m_report.md`, Part 2; log `logs/changsha_lt1700_this_folder/`, tables `rule_tables.md`):

| | Answer every frame | With the rule (relgap <= 0.227) |
|---|---|---|
| % of max score | -7.3% (-175 points) | **24.0%** (576 points) |
| Frames answered | 240 | 173 (67 refused) |
| Wrong answers | 82 (34.2%) | **37** (15.4%) |
| Best possible | | 61.0% |

The rule removed 45 of 82 wrong answers and cost 15 right frames and 7 in-between ones; 37 wrong answers still got through (relgap 0.25-0.53). AUC right vs wrong 0.821; Youden threshold 0.160 on that run. The truth is among the top-4 coarse candidates on 217 of 240 frames (90%), exactly as in the old base run, so the coarse search is not the problem: the coarse-rank winner (tuned on Rajasthan) often picks a look-alike on Changsha (82 wrong against 23 frames where the truth was missing). The old base run with the same rule on the same frames gave 53.1% -> 67.7% with 0 wrong answered.

### 5.1 Tile consensus on the same 240 frames (run C)
Cut each flattened frame into 3 x 3 overlapping tiles, search each +-250 m around the answer, and answer only if at least 4 of the 9 tile votes land within 1.5 or 2 sigma (from `design_decisions/tile_consensus_report.md`; logs `logs/tile_consensus/chs240_features.csv`, `chs240_tiles.csv`, `chs240_frames.txt`):

| Rule on run B's answers | % of max score | Wrong answered | Refused |
|---|---|---|---|
| Answer every frame | -7.3% | 82 | 0 |
| relgap <= 0.227 | 24.0% | 37 | 67 |
| Tile >= 4/9, tolerance 1.5 sigma | 55.8% | 2 | 95 |
| Tile >= 4/9, tolerance 2 sigma | 57.5% | 3 | 86 |
| Best possible | 61.0% | | |

Inside the relgap-refused zone, tile consensus released 12 of 15 right frames and 1 of 45 wrong ones (AUC 0.86 -> 0.91, 0.94 at 2 sigma). Among the 37 confident wrong answers the relgap rule lets through, tile consensus refuses 36 at a cost of 5 of 132 right frames. The 4/9 bar was chosen on Rajasthan 182, so Changsha is an out-of-sample check for it. Run A has not been re-scored with the tile rule (that needs a re-run with `--reject tile`).

## 6. Older runs of the same 360 frames: base CFOG, sobel5 and grad1.5 (run D)
From the older packages (16 candidates, winner by fine score, gates off, no calibration, no DEM; `run_logs/changsha_360_base_sobel5_grad1.5_older_runs/`, report `design_decisions/changsha_cfog_runs_report.md`). Height x error in sigma, % of frames, 60 per altitude:

| Altitude | | ≤1σ | 1–2σ | 2–4σ | 4–8σ | >8σ wrong | within 2σ | Score | Median error |
|---|---|---|---|---|---|---|---|---|---|
| 700 m | base | 73.3 | 11.7 | 8.3 | 0.0 | 6.7 | 85.0 | 0.695 | 4.2 m |
| | sobel5 | 71.7 | 10.0 | 11.7 | 0.0 | 6.7 | 81.7 | 0.678 | 4.4 m |
| | grad1.5 | 71.7 | 10.0 | 13.3 | 0.0 | 5.0 | 81.7 | 0.717 | 4.4 m |
| 900 m | base | 48.3 | 13.3 | 16.7 | 1.7 | 20.0 | 61.7 | 0.213 | 10.0 m |
| | sobel5 | 53.3 | 11.7 | 11.7 | 3.3 | 20.0 | 65.0 | 0.238 | 9.1 m |
| | grad1.5 | 50.0 | 10.0 | 15.0 | 1.7 | 23.3 | 60.0 | 0.138 | 10.7 m |
| 1200 m | base | 80.0 | 5.0 | 5.0 | 0.0 | 10.0 | 85.0 | 0.645 | 5.3 m |
| | sobel5 | 78.3 | 5.0 | 5.0 | 0.0 | 11.7 | 83.3 | 0.595 | 5.1 m |
| | grad1.5 | 76.7 | 6.7 | 5.0 | 0.0 | 11.7 | 83.3 | 0.588 | 5.3 m |
| 1500 m | base | 71.7 | 6.7 | 5.0 | 6.7 | 10.0 | 78.3 | 0.572 | 6.2 m |
| | sobel5 | 71.7 | 5.0 | 6.7 | 6.7 | 10.0 | 76.7 | 0.567 | 6.7 m |
| | grad1.5 | 68.3 | 8.3 | 8.3 | 3.3 | 11.7 | 76.7 | 0.525 | 6.9 m |
| 1700 m | base | 46.7 | 0.0 | 1.7 | 0.0 | 51.7 | 46.7 | −0.562 | 125.4 m |
| | sobel5 | 46.7 | 0.0 | 1.7 | 0.0 | 51.7 | 46.7 | −0.562 | 129.3 m |
| | grad1.5 | 46.7 | 0.0 | 1.7 | 0.0 | 51.7 | 46.7 | −0.562 | 127.4 m |
| 2000 m | base | 86.7 | 8.3 | 0.0 | 0.0 | 5.0 | 95.0 | 0.817 | 5.9 m |
| | sobel5 | 88.3 | 6.7 | 0.0 | 0.0 | 5.0 | 95.0 | 0.823 | 6.3 m |
| | grad1.5 | 86.7 | 8.3 | 0.0 | 0.0 | 5.0 | 95.0 | 0.817 | 6.7 m |
| **ALL** | **base** | 67.8 | 7.5 | 6.1 | 1.4 | 17.2 | 75.3 | **0.397** | 6.0 m |
| | **sobel5** | 68.3 | 6.4 | 6.1 | 1.7 | 17.5 | 74.7 | **0.390** | 6.1 m |
| | **grad1.5** | 66.7 | 7.2 | 7.2 | 0.8 | 18.1 | 73.9 | **0.371** | 6.4 m |

Scores on all 360 frames: base 0.397, sobel5 0.390, grad1.5 0.371 (differences against base -0.007 and -0.026, neither significant); without the 1700 m night sequence 0.621 / 0.614 / 0.592. With the relgap <= 0.227 rule applied to these logs (from `design_decisions/rejection_rule_record.md`): base 0.397 -> 0.676 (62 wrong, none answered wrong), sobel5 0.390 -> 0.669, grad1.5 0.372 -> 0.647; AUC of relgap 0.988 / 0.989 / 0.988.

### 6.1 Older runs against run A

| | Answer every frame | relgap <= 0.227 | Wrong answered with the rule |
|---|---|---|---|
| Run D, base CFOG (16 candidates, fine-score winner) | 0.397 (62 wrong) | 0.676 | 0 |
| Run D, sobel5 (16 candidates, fine-score winner) | 0.390 (63 wrong) | 0.669 | 0 |
| **Run A, sobel5 + top 4 + coarse-score winner** | **-0.006 (116 wrong)** | **0.377** | **38** |

The two pipelines were run on the same 360 frames with the same map and no DEM. The new default (top 4, winner by the highest coarse score) is much worse on Changsha than the older base CFOG with the fine-score winner: nearly twice as many frames end wrong and the rule can no longer catch them. This matches the diagnosis in section 5 (the coarse-rank winner tuned on Rajasthan picks look-alikes on Changsha) and is the main finding for this dataset. Treat the comparison as indicative: the older runs are from another code snapshot and a different machine (base reproduction against its own saved run: 0.397 vs 0.405, two frames moved more than 20 m).

## 7. Conclusions for Changsha
1. On the full 360-frame run the pipeline scores 0.377 with the relgap rule (-0.006 without it); 38 confident wrong answers still get through. Excluding the city5 night sequence and/or the 900 m band raises the score (0.416-0.512 at 0.227) but does not change the picture.
2. The threshold is not what limits Changsha: the score is flat at 0.36-0.38 (360 frames) from relgap 0.15 to 0.40, and 0.197 vs 0.227 changes it by +0.003. The bootstrap optimum is about 0.32-0.36 (interval 0.14-0.39), so 0.227 is inside or slightly below the interval.
3. The weak spots are repetitive or low-contrast scenes (village2_day, village2_night&fog, city2_night) and the 1700 m night sequence, not missing image area.
4. Against the older base-CFOG runs (62 wrong, 0.397 -> 0.676) the current top-4 / coarse-rank pipeline is clearly worse on this dataset (116 wrong, 0.377). A better winner choice (for example tile consensus, which gave 57.5% on run B's frames) is the main lever, not the refusal threshold.

## 8. Caveats
- Changsha is synthetic imagery of one orthophoto, with exact nadir and exact height; frames in a sequence are not independent (20 sequences).
- Subsets that drop the 900 m band or the night sequence are chosen by outcome and describe easier data, not the dataset.
- Refusing a frame is assumed to score 0 (not confirmed against the competition rules).
- Tile-consensus figures (run C) are for the earlier 240-frame run, not run A. The older run-D numbers come from different code and are given for context.

## 9. Where things are in this folder
- Run A (360 frames, sobel5, top 4, relgap) and its subsets: `run_logs/changsha_360_sobel5_top4_relgap/`.
- Run D (older base CFOG, sobel5, grad1.5): `run_logs/changsha_360_base_sobel5_grad1.5_older_runs/`.
- Runs B and C (earlier 240-frame run and its tile-consensus experiment) were deleted from this folder on 28 Nov 2026 as superseded by run A; their numbers in sections 5 and 5.1 are kept as text only. They are still in `zips/changsha_runs_pack_28nov2026.zip` (`logs/changsha_lt1700_this_folder/`, `logs/tile_consensus/`).
- The Changsha images and the 0.6 m map are not in this folder.
- Test set: `data/test_sets/changsha_360_disc5km.csv`. The original pack is `zips/changsha_runs_pack_28nov2026.zip`.
