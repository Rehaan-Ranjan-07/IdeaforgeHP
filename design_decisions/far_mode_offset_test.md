<!-- Copied into ideaforge_sobel5_top4_youdenStat on 25 Nov 2026 as a record. File paths inside refer to the original repo (ideaforge_pipeline) unless they point into runs/. -->

# Far-mode offset test (24 Nov 2026)

How well the model finds the photo's position when the given start point is **1–5 km** from the truth, on frames
taken at **800 m and above**, measured as error in σ per height range.

## 1. The test (the only correct form)

- **Start point:** the true position moved by a random distance, uniform in **1–5 km**, in a random direction.
  - Each frame gets its own distance and direction (seeded by its file name, so reruns are identical).
  - Each frame keeps the same direction in every offset set.
  - A direction is redrawn only if the search area would fall off the map (< 95% of it on valid map pixels).
- **Frames:** only those taken at **800 m and above**: 214 of the 500 Rajasthan frames (807–2017 m).

  | Height | 800–1200 m | 1200–1600 m | 1600–2000 m | 2000–2100 m |
  |---|---|---|---|---|
  | Frames | 64 | 88 | 30 | 32 |

  Start offsets: 56 / 45 / 54 / 59 frames in 1–2 / 2–3 / 3–4 / 4–5 km.
- **Search:** far mode (whole-area search) only. Near mode checks only a small window around the start point and is
  not valid at these distances.
- **Every estimate is answered** (no final rejection). The old safety rule's verdict is only logged.
- **Scoring:** σ = √(8² + (3·max(h,100)/f)²), f = 202.4 px. Points +10 (≤1σ) / +6 (≤2σ) / +3 (≤4σ) / 0 (≤8σ) /
  −20 (>8σ). Score = Σ points / (10 × frames).

### Search area: why it must reach 5 km
The first run searched a ±2.5 km square (the problem statement's 5 km × 5 km square). With offsets up to 5 km the
truth then lies outside the square by construction:

| Start offset | Truth inside a ±2.5 km square |
|---|---|
| ≤ 2.5 km | always |
| 2.5–3.54 km | only toward a corner |
| > 3.54 km (half diagonal) | never |

In that run 119 of 214 frames (56%) had the truth outside, and those caused 114 of the 131 wrong answers. To
measure the matcher and not the geometry, the search now covers **±5 km** (`--area-radius 5000`, a square that
contains the whole 5 km circle), so the truth is always inside.

## 2. What was changed for this approach

**No pipeline code changed.** Everything below is new test data, new scripts, or command-line settings.

| Change | Where | Why |
|---|---|---|
| 800 m+ subset of the 1–5 km set | `data/test_rajasthan/meta/offsets_alt800/meta_off1000_5000.csv` | Same rows as `offsets/meta_off1000_5000.csv` (500 frames), filtered to `alt >= 800`. Start points unchanged. |
| Search radius 5 km | run flag `--area-radius 5000` | truth always inside the search area (section 1) |
| No time limit per photo | run flag `--time-budget 0` (was 22 s) | a 4× larger area must not be cut short; the slowest test frame took 25.7 s |
| Height × σ table | `scripts/eval/height_sigma_table.py` | the table asked for: % of frames ≤1σ / 1–2σ / 2–4σ / 4–8σ / >8σ / no estimate per height range, plus running totals and score; split all / truth inside / truth outside; 200 m ranges; by start offset |
| Progress bar (terminal) | `scripts/eval/progress_bar.ps1` | live bar in a terminal tab |
| Progress window | `scripts/eval/progress_window.py` | always-on-top window: frames, elapsed, average s/frame, time left, finish time |

Unchanged from the shipped 5 km config: `--dem data/dem_rajasthan --refine --crop-sigma 2.4 --no-fallback
--map-pyramid --feature-map <BAND.base.feat2.tif> --area-log-cands`, original edge kernel.

### Commands
```powershell
# 5 km search, 214 frames (resumable: rerun the same line to continue)
python scripts/eval/run_offset_suite.py --tag far_1to5km_alt800_r5k --sets-dir data/test_rajasthan/meta/offsets_alt800 --only off1000_5000 --area-radius 5000 --time-budget 0
# table
python scripts/eval/height_sigma_table.py --run results/rajasthan/offsets/far_1to5km_alt800_r5k
# progress window
pythonw scripts/eval/progress_window.py results/rajasthan/offsets/far_1to5km_alt800_r5k/run_off1000_5000.log
```
Run with `KMP_DUPLICATE_LIB_OK=TRUE` on the ideaforge env (`run_offset_suite.py` sets it).

### Run hygiene
- **Run only one far-mode job at a time.** On 24 Nov two jobs shared the GPU: frames slowed from ~9 s to 13–23 s, and
  frames went past the 22 s limit, which cuts their search short and changes their result.
- Runs save every 10 frames and resume with the same command.

## 3. Outcomes so far

### 3.1 Earlier test, withdrawn (wrong)
75 frames, 15 per height band, **all chosen with the truth inside the ±2.5 km square** (offsets 1.0–3.3 km, median
1.9 km), all heights (`edge_variants/area_off1000_5000_in15/`). Base: 76.0% within 2σ, 17.3% wrong, score 0.301.
**Not valid:** choosing only frames whose truth is inside makes the result look better than it is.

### 3.2 ±2.5 km square, 214 frames ≥ 800 m, offsets 1–5 km
`results/rajasthan/offsets/far_1to5km_alt800/`. Median 8.9 s/frame, no frame hit the time limit.

**All frames (% of frames per height range)**

| Height | Frames | σ (m) | ≤1σ | 1–2σ | 2–4σ | 4–8σ | >8σ wrong | Within 2σ (running total) | Score |
|---|---|---|---|---|---|---|---|---|---|
| 800–1200 m | 64 | 17.6 | 20.3 | 21.9 | 0.0 | 0.0 | 57.8 | 42.2 | −0.822 |
| 1200–1600 m | 88 | 22.1 | 27.3 | 13.6 | 1.1 | 1.1 | 56.8 | 40.9 | −0.778 |
| 1600–2000 m | 30 | 28.7 | 0.0 | 36.7 | 6.7 | 0.0 | 56.7 | 36.7 | −0.893 |
| 2000–2100 m | 32 | 30.9 | 0.0 | 3.1 | 9.4 | 3.1 | 84.4 | 3.1 | −1.641 |
| **All** | **214** | 22.1 | 17.3 | 17.8 | 2.8 | 0.9 | **61.2** | 35.0 | **−0.936** |

**Only the 95 frames whose truth is inside the square**

| Height | Frames | ≤1σ | Within 2σ | Within 4σ | Wrong | Coarse search listed the right place |
|---|---|---|---|---|---|---|
| 800–1200 m | 31 | 38.7 | 80.6 | 80.6 | 19.4 | 87% |
| 1200–1600 m | 40 | 57.5 | 85.0 | 87.5 | 12.5 | 98% |
| 1600–2000 m | 13 | 0.0 | 84.6 | 100 | 0.0 | 62% |
| 2000–2100 m | 11 | 0.0 | 9.1 | 36.4 | 54.5 | 27% |
| **All** | **95** | 36.8 | 74.7 | 81.1 | 17.9 | — |

**Causes of the 131 wrong answers:** truth outside the square 114; coarse search never listed the right place 9;
a look-alike place won 8.

**By start offset:** within 2σ 71% / 67% / 9% / 0% and wrong 18% / 31% / 89% / 100% for 1–2 / 2–3 / 3–4 / 4–5 km.
The drop above 3 km is the square, not the matcher.

**What it says**
- When the place can be found, 800–2000 m works reasonably: 81–85% within 2σ.
- **2000–2100 m is the weak spot:** even with the truth inside, the coarse search lists the right place for only
  27% of frames (54.5% wrong).
- 1600–2100 m never reaches ≤1σ (0%): the answers land at 1–4σ, a precision limit at these heights.
- The old safety rule would have answered 55 of 214 frames, 2 of them wrong (score 0.179 vs −0.936). That is the
  rejection question set aside for later (item 4).

### 3.3 ±5 km search, 214 frames ≥ 800 m, offsets 1–5 km — running
`results/rajasthan/offsets/far_1to5km_alt800_r5k/`, started 24 Nov 15:25.
Timing test on 5 frames: median 9.5 s/frame (5.4–25.7 s), all 5 within 8σ, score 0.840.
This run was **stopped at frame 85 of 214** (80 frames saved; it used the precomputed feature map, so it is not
comparable to the kernel test) and replaced by the live-feature runs of section 5.

## 4. Open points
- Does the 4× larger area add look-alike wins (8 at ±2.5 km)? Section 3.3 answers this.
- 2000–2100 m coarse misses: candidates are the vignette / edge work (`docs/stage3_report.md`, section 5) and the
  coarse search's map detail at these heights.
- If the finals keep the start point within ±2.5 km, a 1–2.5 km test with the ±2.5 km square is the matching test.
- The search area is a square; a true 5 km circle would need a small code change (drop candidates beyond 5 km).

## 5. Edge-kernel comparison in far mode (24 Nov 2026): sobel5 and grad1.5 vs base

### 5.1 Setup
- **Frames:** 60 of the 214 frames at 800 m and above, **15 per height range** (800–1200, 1200–1600, 1600–2000,
  2000–2100 m), random with seed 0: `data/test_rajasthan/meta/offsets_alt800_s60/meta_off1000_5000.csv`. Same start
  points as the full set (1–5 km off, random direction; median 3.1 km). The full 214-frame run was too slow
  (about 40 min per variant, 2 h 10 min for three), so it was stopped after 70 base frames.
- **Search:** far mode, **±5 km** (`--area-radius 5000`) so the truth is always inside; **no time limit**
  (`--time-budget 0`, new option of `run_edge_variants.py`, default still 22 s); every estimate answered.
- **Live map features for every variant**, base included: no `--feature-map`, `--area-pool 2`. Only the edge flag
  differs: base = none, sobel5 = `--edge-ksize 5`, grad1.5 = `--edge-grad 1.5`.
- One job at a time, run in that order. Base was rerun on the 60 frames (21 were already done in the full run, but
  some of those timings were taken while other scripts ran).
- **Reading the tables:** 15 frames per range is below the 30-frame bar, so every per-range number is noisy. The
  ALL row weights the four ranges equally (the full set has 64 / 88 / 30 / 32 frames), so it is not comparable to the
  214-frame tables above. The "truth inside" flag in the set is for ±2.5 km; `far_variant_report.py` recomputes it
  for ±5 km (always true here).
- Files: `results/rajasthan/edge_variants/far_r5k_alt800_live_s60/` (`report.log` = all tables,
  `height_sigma_<variant>.csv`, `per_frame.csv`, `pred_<variant>.csv`). Script: `scripts/eval/far_variant_report.py`.

### 5.2 Height range × error in σ (% of frames; cumulative columns = within 1σ / 2σ / 4σ / 8σ)
**ALL 60 frames**

| Variant | ≤1σ | 1–2σ | 2–4σ | 4–8σ | >8σ wrong | no est | within 2σ | Score |
|---|---|---|---|---|---|---|---|---|
| base | 23.3 | 35.0 | 6.7 | 0.0 | 35.0 | 0 | 58.3 | −0.237 |
| sobel5 | 25.0 | 36.7 | 3.3 | 0.0 | 35.0 | 0 | 61.7 | −0.220 |
| grad1.5 | 23.3 | 33.3 | 3.3 | 1.7 | 38.3 | 0 | 56.7 | −0.323 |

**Per height range** (score / within 2σ % / wrong %; 15 frames each; full σ bins in `report.log`)

| Height | σ (m) | base | sobel5 | grad1.5 |
|---|---|---|---|---|
| 800–1200 m | 17.6 | 0.387 / 86.7 / 13.3 | 0.560 / 93.3 / 6.7 | 0.587 / 93.3 / 6.7 |
| 1200–1600 m | 22.3 | 0.320 / 80.0 / 20.0 | 0.320 / 80.0 / 20.0 | −0.053 / 66.7 / 33.3 |
| 1600–2000 m | 28.9 | 0.020 / 60.0 / 20.0 | 0.067 / 66.7 / 20.0 | 0.040 / 66.7 / 20.0 |
| 2000–2100 m | 30.9 | −1.673 / 6.7 / 86.7 | −1.827 / 6.7 / 93.3 | −1.867 / 0.0 / 93.3 |

### 5.3 Why answers are wrong (all 60 frames; the truth is inside the search area in every one)
| Variant | Coarse search listed the right place | Wrong: coarse miss | Wrong: look-alike won | Wrong total |
|---|---|---|---|---|
| base | 66.7% | 13 | 8 | 21 |
| sobel5 | 70.0% | 13 | 8 | 21 |
| grad1.5 | 68.3% | 15 | 8 | 23 |

"Listed" uses the precise check's real ±60 m square window (`offset_report.py` uses a circle; see
`far_variant_report.py`). It is still approximate: the final refine step can move an answer beyond that window.
**At 2000–2100 m, 11 of 15 frames are coarse misses for every variant**: the right place never becomes a candidate.

### 5.4 Paired comparison on the same frames (score difference vs base, bootstrap 95% interval)
| Range | sobel5: Δ score (95% interval), better / worse / same | grad1.5: Δ score (95% interval), better / worse / same |
|---|---|---|
| **ALL (60)** | **+0.017 (−0.147 … +0.185), 4 / 3 / 53** | **−0.087 (−0.323 … +0.147), 4 / 5 / 51** |
| 800–1200 m | +0.173 (−0.053 … +0.547), 2 / 1 / 12 (noisy) | +0.200 (0.000 … +0.573), 2 / 0 / 13 (noisy) |
| 1200–1600 m | 0.000, 0 / 0 / 15 (noisy) | −0.373 (−0.920 … 0.000), 0 / 2 / 13 (noisy) |
| 1600–2000 m | +0.047 (−0.433 … +0.540), 2 / 1 / 12 (noisy) | +0.020 (−0.460 … +0.520), 1 / 1 / 13 (noisy) |
| 2000–2100 m | −0.153 (−0.460 … 0.000), 0 / 1 / 14 (noisy) | −0.193 (−0.693 … +0.267), 1 / 2 / 12 (noisy) |

**The 7 frames where sobel5 and base differ:**
- Better (4): two frames go from wrong to answered (883 m and 1859 m), and two improve from 6 to 10 points.
- Worse (3): two go from 3 points to wrong (1854 m and 2011 m), one drops from 10 to 6 points.
- So the wrong count is 21 for base and 21 for sobel5. sobel5 **reshuffles** which frames are wrong; it does not fix them.

### 5.5 Latency (seconds per frame, no time limit)
| Variant | median | mean | 90th pct | map read | features | coarse matching | precise checks | candidates checked |
|---|---|---|---|---|---|---|---|---|
| base | 11.2 | 13.6 | 22.4 | 2.16 | 0.32 | 1.73 | 9.35 | 13.4 |
| sobel5 | 11.7 | 12.6 | 18.6 | 1.87 | 0.32 | 1.77 | 8.60 | 13.4 |
| grad1.5 | 11.0 | 12.1 | 18.5 | 1.86 | 0.31 | 1.66 | 8.26 | 13.6 |

By height (mean s/frame, base / sobel5 / grad1.5): 800–1200 m 8.5 / 10.2 / 8.2; 1200–1600 m 9.6 / 9.8 / 9.8;
1600–2000 m 13.4 / 13.6 / 13.8; 2000–2100 m 22.7 / 16.6 / 16.5.
- At 2000–2100 m base is slower than the other two with the **same** number of candidates checked (16), so this is
  not a kernel cost. Base ran first, so a cold disk cache or other load is likely, but the cause was not measured.
  Read base's 2000–2100 m time as an upper bound.
- Where the load was the same (the other three height ranges), the three variants are within about 1–2 s of each
  other. The stage split (map read, features, matching, precise checks) is the same for all three, except for the
  base map-read and precise-check differences just described.
- The latency is set by how many candidates are checked (about 10 at 800–1200 m, 16 at 1600 m and above), not by
  the kernel.

### 5.6 Verdict
- **sobel5 makes no measurable difference in far mode at ≥ 800 m.** Score +0.017, interval −0.147 … +0.185;
  within 2σ 61.7% against 58.3%; wrong 35.0% for both. 53 of 60 frames score identically.
  - Where it moves: it helps at 800–1200 m (+0.173) and slightly at 1600–2000 m, and loses at 2000–2100 m
    (−0.153); every one of these ranges has 15 frames, so none of it is distinguishable from noise.
  - Time cost: none that can be separated from run-to-run load.
- **grad1.5 is not better than base:** −0.087 overall, with a loss of −0.373 at 1200–1600 m (two frames) and more
  coarse misses (15 against 13). It is the same direction as the 75-frame ±2.5 km result in `stage3_report.md` §4.6.
- **The kernel is not what limits far mode.** 21 of 60 frames are wrong with every kernel: 13 where the coarse search
  never listed the right place, 8 where a look-alike won. At 2000–2100 m the coarse search misses 11 of 15.
- The wrong share is higher with a ±5 km search than with the truth-inside frames of the ±2.5 km search
  (35% against 17.9% on a different, larger sample), as expected from 4× the area: more look-alikes and more
  coarse misses.
- **Limit of this test:** 60 frames (15 per range) can only show effects of about ±0.15 in score. A real difference
  of +0.03 would need hundreds of frames; the 214-frame run was cut for time.

## 6. Far mode, base vs sobel5 on all 182 frames at 800–2000 m (24 Nov 2026)

### 6.1 Setup
- **Frames:** every Rajasthan frame with 800 m ≤ altitude < 2000 m: **182** (800–1200 m: 64, 1200–1600 m: 88,
  1600–2000 m: 30). The 32 frames at 2000 m and above are left out. Set:
  `data/test_rajasthan/meta/offsets_800_2000/meta_off1000_5000.csv` = the rows of `offsets/meta_off1000_5000.csv` in
  that height range, same start points (truth moved 1–5 km in a random direction; 46 / 42 / 46 / 48 frames per 1 km
  step, median 3.1 km).
- Same settings as section 5: far mode, ±5 km search (truth always inside), no time limit, live map features
  (`--area-pool 2`) for both kernels; base = no flag, sobel5 = `--edge-ksize 5`. One job at a time, fresh runs for
  both (base 30.7 min, sobel5 29.9 min).
- Results: `results/rajasthan/edge_variants/far_r5k_800_2000_live/` (`report.log` has every table).

### 6.2 Height range × error in σ (% of frames)
| Height (frames) | | ≤1σ | 1–2σ | 2–4σ | 4–8σ | >8σ wrong | within 2σ | Score |
|---|---|---|---|---|---|---|---|---|
| 800–1200 m (64) | base | 42.2 | 45.3 | 0.0 | 0.0 | 12.5 | 87.5 | 0.444 |
| | sobel5 | 43.8 | 45.3 | 0.0 | 0.0 | 10.9 | 89.1 | 0.491 |
| 1200–1600 m (88) | base | 65.9 | 17.0 | 3.4 | 0.0 | 13.6 | 83.0 | 0.499 |
| | sobel5 | 64.8 | 14.8 | 4.5 | 0.0 | 15.9 | 79.5 | 0.432 |
| 1600–2000 m (30) | base | 0.0 | 56.7 | 13.3 | 0.0 | 30.0 | 56.7 | −0.220 |
| | sobel5 | 3.3 | 60.0 | 10.0 | 0.0 | 26.7 | 63.3 | −0.110 |
| **ALL (182)** | **base** | 46.7 | 33.5 | 3.8 | 0.0 | **15.9** | **80.2** | **0.361** |
| | **sobel5** | 47.3 | 33.0 | 3.8 | 0.0 | **15.9** | **80.2** | **0.363** |

No frame got "no estimate". Median error: base 21.3 m, sobel5 21.9 m (about 1.0σ).

### 6.3 sobel5 against base on the same frames
| Range (frames) | Δ score (95% interval) | better / worse / same |
|---|---|---|
| **ALL (182)** | **+0.002 (−0.071 … +0.073)** | 9 / 7 / 166 |
| 800–1200 m (64) | +0.047 (−0.006 … +0.134) | 3 / 1 / 60 |
| 1200–1600 m (88) | −0.067 (−0.177 … +0.010) | 3 / 5 / 80 |
| 1600–2000 m (30, at the noise limit) | +0.110 (−0.153 … +0.387) | 3 / 1 / 26 |

- 166 of 182 frames score exactly the same. Of the 16 that differ, 9 are better and 7 worse (sign test p = 0.8).
- **Wrong answers: 29 with either kernel; 26 are the same frames.** sobel5 fixes 3 (884, 1859, 1886 m) and breaks 3
  (1388, 1533, 1854 m). The other 10 changes move one σ band (6 ↔ 10 or 6 → 3 points).

### 6.4 Why answers are wrong
| | Coarse search listed the right place | Coarse miss | Look-alike won | Wrong |
|---|---|---|---|---|
| base | 91.2% | 9 | 20 | 29 |
| sobel5 | 90.1% | 11 | 18 | 29 |

With all heights below 2000 m the coarse search finds the place for about 91% of frames. Most wrong answers (18–20 of
29) are now **look-alikes winning** the precise check, not coarse misses. 1600–2000 m is the weak range for both
(30% / 27% wrong; coarse search finds the place for 67%).

### 6.5 Latency (seconds per frame)
| | median | mean | 90th pct | map read | features | coarse matching | precise checks | candidates checked |
|---|---|---|---|---|---|---|---|---|
| base | 9.8 | 10.1 | 15.2 | 1.42 | 0.31 | 1.86 | 6.53 | 10.9 |
| sobel5 | 9.8 | 9.9 | 14.2 | 1.40 | 0.29 | 1.78 | 6.39 | 10.9 |

By height (mean, base / sobel5): 800–1200 m 7.7 / 7.6, 1200–1600 m 10.4 / 10.1, 1600–2000 m 14.6 / 14.1. Same
cost; the time is set by the number of candidates checked (8 / 11 / 16 per height range).

### 6.6 Verdict
- **sobel5 makes no difference in far mode at 800–2000 m:** score 0.361 → 0.363 (+0.002, interval −0.071 …
  +0.073), the same 80.2% within 2σ and the same 15.9% wrong. With 182 frames the test can rule out a change larger
  than about ±0.07.
- Per range it leans + at 800–1200 m (+0.047) and 1600–2000 m (+0.110) and − at 1200–1600 m (−0.067); every
  interval includes 0, and the frame-level picture is a reshuffle (3 wrong fixed, 3 wrong added).
- **No time cost.**
- This matches the 60-frame result (section 5). What limits far mode here is look-alikes winning the precise check
  (18–20 of 29 wrong) and coarse misses (9–11); the edge kernel changes neither.
