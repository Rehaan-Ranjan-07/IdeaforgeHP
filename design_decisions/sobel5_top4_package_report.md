<!-- Copied into ideaforge_sobel5_top4_youdenStat on 25 Nov 2026 as a record. File paths inside refer to the original repo (ideaforge_pipeline) unless they point into runs/. -->

# sobel5 CFOG + top 4 coarse candidates + fine matching on those 4

25 Nov 2026. Rajasthan far mode (start point 1–5 km off, ±5 km search), 182 frames at 800–2000 m, one thermal camera
(320×256 px, fx 202.4 px), RTX 4050 Laptop GPU. Everything here can be re-run from this folder; section 10 says how.

## 1. Summary

**What it is.** The same CFOG pipeline with three changes, all switched on by flags (defaults unchanged):

| # | Change | Flag |
|---|---|---|
| 1 | **sobel5**: the CFOG gradient uses a 5×5 Sobel derivative instead of 3×3 (CPU and GPU) | `--edge-ksize 5` |
| 2 | **Top 4**: only the 4 best coarse candidates get the precise (fine) check, instead of up to 16 | `--area-topk 4` |
| 3 | **Coarse rank**: among the checked candidates, the winner is the one with the highest *coarse* score that passes the score bar and the crop test (instead of the highest *fine* score) | `--area-rank coarse` |

**Result on 182 frames** (real run of the package configuration against real runs of base and sobel5):

| | base CFOG, 16 candidates | sobel5, 16 candidates | **package: sobel5 + top 4 + coarse rank** |
|---|---|---|---|
| Score | 0.361 | 0.363 | **0.404** |
| Within 1σ / 2σ / 4σ | 46.7 / 80.2 / 84.1% | 47.3 / 80.2 / 84.1% | 47.3 / 81.3 / 85.7% |
| Wrong (> 8σ) | 15.9% (29 frames) | 15.9% (29) | **14.3% (26)** |
| Candidates given the fine check | 10.9 | 10.9 | **4.0** |
| Time per frame, mean (median) | 10.1 s (9.8) | 9.9 s (9.8) | **7.3 s (6.8)** |
| Time for the 182 frames | 30.7 min | 29.9 min | **22.1 min** |

**Why it is better, in plain terms**
1. **Faster, measured twice.** 1.35× on a 10-image smoke test and 1.38× over all 182 frames (mean time per frame −28%). The precise stage falls from 6.5 s to 3.6 s per frame.
2. **At least as accurate, probably slightly better.** Score +0.043 against base (+0.4 points per frame of 10), 3 fewer wrong answers, and against sobel5 alone 3 frames fixed and none broken. **This is not statistically significant** (p = 0.25–0.33); read it as "no loss, small likely gain", not as proven.
3. **It uses the better judge.** The coarse score ranks the true place first on 93% of frames, the fine score on 85% (section 6), so choosing by the coarse score removes look-alike mistakes that the fine score makes.

**What the package does not show.** (a) sobel5 itself adds almost nothing: +0.002 score on these frames, not significant (section 5); the accuracy gain comes from the coarse rank. (b) The coarse-rank idea was found on these same 182 frames, so the run is a check on the idea, not an independent test; it needs a fresh test (section 9). (c) The speed-up is 1.35–1.4×, not 2×: about 1.7 s per frame is fixed work that does not depend on the number of candidates (section 7).

## 2. How the pipeline works, and what changes

Per photo: flatten it to a north-up metric view (needs metadata and DEM) → **coarse search**: slide the whole photo over the
whole ±5 km map window on the GPU, scoring each place with the CFOG edge-direction correlation, and keep the best K separated
peaks as candidates → **fine check** of each candidate: a precise search in a small window (±60–100 m) around it, which gives
its *fine score*, its position and a crop-consistency test → **decide** which candidate to answer → tilt/position **refinement** of the winner.

- **CFOG** (`ppt/matching/dense.py`, GPU copy `ppt/search/area.py: cfog_torch`): per pixel, 9 unsigned edge-direction channels from a
  Gaussian pre-blur (1 px) and a gradient; pooled (σ 2.5 px), smoothed across directions, and normalised to length 1 per pixel.
  The photo is slid over the map with a normalised correlation (FFT). **sobel5** replaces the 3×3 Sobel gradient by a separable 5×5
  derivative: [−1, −2, 0, 2, 1]/8 along the axis and [1, 4, 6, 4, 1]/16 across (`cv2.getDerivKernels(1, 0, 5, normalize=True)`),
  with the same reflect-101 border on the CPU and GPU. Kernel scale does not matter because every pixel's vector is normalised.
- **Coarse score** = the best correlation value at a candidate in the coarse search (photo and map shrunk to a 5–10 m cell, features
  pooled 2×2, a few small turn angles, one scale band per height). Typical values on Rajasthan: 0.16 at the true place, 0.08 at look-alikes.
- **Fine score** = the same kind of correlation at the photo's own pixel size inside the small window, best of several turn/scale tries.
- **Top K** (`--area-topk`, default 16): how many coarse peaks get a fine check. Candidates are in coarse order, so the first 4 of 16 are the top 4.
- **Rank** (`--area-rank`, new): `fine` = the old choice (highest fine score among candidates that pass the score bar, fine ≥ 0.10, and the
  crop test, then the margin / block-vote / re-check rule). `coarse` = highest *coarse* score among the candidates that pass the same bar
  and crop test; if none passes, the checked candidate with the highest coarse score; then the unchanged ±250 m re-check around the winner.
  Final rejection is off in this code (every frame gets an answer), as in the 23 Nov code the tests ran on.

Code changes against the edge-kernel branch (`3db4c15`): `ppt/search/area.py` (`_rank_pick`, `rank` argument, ~45 lines),
`scripts/run_frame.py` (the `--area-rank` flag, default `fine`), `tests/test_area.py` (+39 lines). sobel5 and `--area-topk` were already there.

## 3. How to run

Needs: Python 3.11+, `pip install -r code/requirements.txt` (torch with CUDA for the whole-area mode), and the organiser data that is **not**
in this package: the frames, the metadata CSV, the map GeoTIFFs with their pre-shrunk copies (`scripts/prepare_map.py`), the DEM tiles.
We ran with torch 2.14.1+cu126, numpy 2.4.6, OpenCV 4.13.0.

```powershell
cd code
.\run_sobel5_top4.ps1 -Images <frames folder> -Meta ..\test_sets\rajasthan_182_frames_800_2000m.csv `
    -Maps "<map1.tif>,<map2.tif>" -Dem <dem folder> -Out pred_sobel5_top4.csv
.\run_sobel5_top4.ps1 ... -Baseline      # the original settings (base CFOG, 16 candidates, fine rank) for a before/after run
```
`run_sobel5_top4.sh` is the same for bash. The preset adds the shipped far-mode flags (`--refine --crop-sigma 2.4 --no-fallback
--area-radius 5000 --map-pyramid --area-pool 2 --area-log-cands --time-budget 0`) to `--edge-ksize 5 --area-topk 4 --area-rank coarse`.
On the conda env that loads two OpenMP runtimes the script sets `KMP_DUPLICATE_LIB_OK=TRUE`.

**If you only have the base CFOG repo (commit `d1981ce`)**
- sobel5 alone: `git apply code/patches/cfog_sobel5_vs_d1981ce.patch` (CPU and GPU; check with `python code/verify_edge.py` on a tree that has it).
- Top 4: the flag `--area-topk 4` already exists in base.
- Coarse rank: `code/patches/rank_topk_vs_3db4c15.patch` applies to the edge-kernel code, **not** to `d1981ce` (checked: it fails
  there, because stage 3 changed `area_localize`). Use the `code/` folder of this package as the working tree.
- **Warning:** top 4 *without* the coarse rank is worse than today. Offline replay on the logged candidates: sobel5 with 4 candidates picked by
  the fine score scores 0.316 (17.6% wrong) against 0.363 with 16. The fine score picks look-alikes; fewer candidates only remove the chance to recover.

## 4. Results on 182 frames: σ tables

σ = √(8² + (3·max(h,100 m)/fx)²) m; points: ≤1σ +10, ≤2σ +6, ≤4σ +3, ≤8σ 0, > 8σ −20; score = points / (10 × frames). Every estimate is answered. % of frames.

| Height (frames) | Run | ≤1σ | 1–2σ | 2–4σ | 4–8σ | >8σ wrong | Within 2σ | Score |
|---|---|---|---|---|---|---|---|---|
| 800–1200 m (64) | base | 42.2 | 45.3 | 0 | 0 | 12.5 | 87.5 | 0.444 |
| | sobel5 | 43.8 | 45.3 | 0 | 0 | 10.9 | 89.1 | 0.491 |
| | **package** | 43.8 | 46.9 | 0 | 0 | **9.4** | 90.6 | **0.531** |
| 1200–1600 m (88) | base | 65.9 | 17.0 | 3.4 | 0 | 13.6 | 83.0 | 0.499 |
| | sobel5 | 64.8 | 14.8 | 4.5 | 0 | 15.9 | 79.5 | 0.432 |
| | **package** | 64.8 | 14.8 | 4.5 | 0 | 15.9 | 79.5 | 0.432 |
| 1600–2000 m (30) | base | 0 | 56.7 | 13.3 | 0 | 30.0 | 56.7 | −0.220 |
| | sobel5 | 3.3 | 60.0 | 10.0 | 0 | 26.7 | 63.3 | −0.110 |
| | **package** | 3.3 | 63.3 | 13.3 | 0 | **20.0** | 66.7 | **0.053** |
| **ALL (182)** | base | 46.7 | 33.5 | 3.8 | 0 | 15.9 | 80.2 | 0.361 |
| | sobel5 | 47.3 | 33.0 | 3.8 | 0 | 15.9 | 80.2 | 0.363 |
| | **package** | 47.3 | 34.1 | 4.4 | 0 | **14.3** | 81.3 | **0.404** |

Little falls in the 2–8σ bands: an answer is either within a couple of σ or it is a different place entirely.
At 1200–1600 m the package equals sobel5 exactly (no frame changes there).

**Paired comparisons** on the same frames (gain in points per frame, maximum 10; score = points / 10; 95% intervals by bootstrap over frames, and in brackets over altitude clusters):

| Comparison | Gain, points per frame (score) | 95% interval, points | Better / worse / same | p (sign / permutation, frames / clusters) |
|---|---|---|---|---|
| **package − base** | **+0.43 (+0.043)** | −0.35 … +1.23 (−0.46 … +2.14) | 11 / 6 / 165 | 0.33 / 0.33 / 0.62 |
| package − sobel5 | +0.41 (+0.041) | 0.00 … +0.95 (0.00 … +1.30) | 3 / 0 / 179 | 0.25 / 0.25 / 0.50 |
| sobel5 − base | +0.02 (+0.002) | −0.71 … +0.74 (−0.51 … +0.97) | 9 / 7 / 166 | 0.80 / 0.97 / 0.93 |

By height, package − base: 800–1200 m +0.88 points (4 better / 1 worse), 1200–1600 m −0.67 (3 / 5), 1600–2000 m +2.73 (4 / 0).

**Band transitions, base → package** (rows = band under base, columns = band under the package; frames)

| | ≤1σ | 1–2σ | 2–4σ | 4–8σ | >8σ |
|---|---|---|---|---|---|
| **≤1σ** | 80 | 3 | 0 | 0 | 2 |
| **1–2σ** | 6 | 54 | 1 | 0 | 0 |
| **2–4σ** | 0 | 0 | 7 | 0 | 0 |
| **4–8σ** | 0 | 0 | 0 | 0 | 0 |
| **>8σ** | 0 | 5 | 0 | 0 | 24 |

11 frames improve, 6 get worse, 165 stay in their band; 5 wrong answers become right and 2 right answers become wrong. Against sobel5 alone the package fixes 3 wrong answers and breaks none, so the 2 right-to-wrong frames are inherited from sobel5 (which breaks 3 in all; the coarse rank restores one).

**Why answers are still wrong** (is a right place, within 8σ, among the candidates the run checked?)

| Run | Candidates checked | Wrong | Right place never listed | Listed but not picked |
|---|---|---|---|---|
| base | 10.9 | 29 | 7 | 22 |
| sobel5 | 10.9 | 29 | 10 | 19 |
| package | 4.0 | 26 | 16 | 10 |

Cutting to 4 candidates loses the right place on 6 more frames (16 vs 10) but removes 9 look-alike mistakes (10 vs 19): net 3 fewer wrong.

## 5. The marginal gain from sobel5

**Short answer: it is a harmless swap with a very small, not statistically significant effect.**

| Test | Frames | Score base → sobel5 | Gain (95% interval) | Better / worse |
|---|---|---|---|---|
| Rajasthan far mode, 800–2000 m (this package) | 182 | 0.361 → 0.363 | +0.002 (−0.071 … +0.074) | 9 / 7 |
| Rajasthan near mode (start ≤ 50 m), all heights | 500 | 0.770 → 0.780 | +0.010 (+0.003 … +0.019) | 19 / 7 |
| same, below 2000 m only | 468 | | +0.007 (−0.000 … +0.015) | 15 / 7 |
| same, 800–2000 m only | 182 | 0.797 → 0.800 | +0.003 (−0.011 … +0.017) | 7 / 6 |
| Changsha synthetic views, far mode (a cross-check, `results/changsha_cross_check.txt`) | 360 | 0.397 → 0.390 | −0.007 (−0.036 … +0.020) | 7 / 8 |

σ table of the near-mode test (500 frames, % of frames; `results/near_mode_500_summary_base_sobel5.csv`):

| | ≤1σ | within 2σ | within 4σ | within 8σ | >8σ wrong | Score | Median error |
|---|---|---|---|---|---|---|---|
| base | 54.6 | 88.4 | 99.4 | 99.4 | 0.6 | 0.770 | 13.7 m |
| sobel5 | 56.6 | 89.2 | 99.4 | 99.4 | 0.6 | 0.780 | 13.2 m |

Near mode by height (score base → sobel5): 0–400 m 0.710 → 0.725, 400–800 m 0.856 → 0.861, 800–1200 m 0.797 → 0.814, 1200–1600 m 0.887 → 0.881,
1600–2000 m 0.530 → 0.530, 2000–2100 m 0.503 → 0.559. Of the +34 points sobel5 gains below 2000 m in near mode, 29 come from frames below 800 m (precision: frames move from 1–2σ into ≤ 1σ); the 2000–2100 m band, whose metadata is suspect, adds a further +0.056 in the all-frames row.

What it does, and does not do:
- **A small precision gain near the truth** (about +0.1 points per frame) and **no change in far-mode finding**: the wrong answers (29) come from look-alikes winning and from places the coarse search never listed, not from the edge kernel.
- **In far mode it reshuffles frames**: 16 of 182 change; 3 wrong answers become right (884, 1859, 1886 m), 3 right answers become wrong (1388, 1533, 1854 m), and 10 move by one σ band (+9 points in total).
  The mechanism (ad hoc check on the logged candidates in `results/pred_*.csv`): sobel5 lowers the fine score at the true place by about 0.006 on average (0.0055 at 800–1200 m, 0.0059 at 1200–1600 m),
  about half the typical gap between the true place and the best look-alike (0.0126), so near-ties flip either way.
- **No time cost** (section 7).
- The accuracy gain in this package comes from the coarse rank, not from sobel5. sobel5 is included because it is harmless and was asked for.

## 6. Why top 4 with the coarse rank

**How often is a right place among the top X coarse candidates?** (16-candidate runs, a candidate counts as right if it would score within 8σ; 182 frames; `results/recall_top_x.csv`)

| X | base: frames (%) | sobel5: frames (%) | A perfect re-ranker would leave wrong (base / sobel5) |
|---|---|---|---|
| 1 | 162 (89.0%) | 159 (87.4%) | 11.0% / 12.6% |
| 2 | 168 (92.3%) | 162 (89.0%) | 7.7% / 11.0% |
| 4 | 169 (92.9%) | 166 (91.2%) | 7.1% / 8.8% |
| 8 | 174 (95.6%) | 168 (92.3%) | 4.4% / 7.7% |
| 16 | 175 (96.2%) | 172 (94.5%) | 3.8% / 5.5% |

By height (base): 800–1200 m 92 / 95 / 95 / 95 / 95% at X = 1 / 2 / 4 / 8 / 16; 1200–1600 m 89 / 91 / 91 / 96 / 97%; 1600–2000 m 83 / 90 / 93 / 97 / 97%.
Top 4 contains the right place for about 91–93% of frames; the curve is nearly flat after 8. The remaining 4–6% have no right place in the 16 candidates at all (a job for the candidate generator, not a re-ranker).

**Which score ranks the true place first?** (frames where the true place and at least one look-alike are among the 16 candidates; the true place is a candidate inside the precise-check window; `results/ranking_quality.csv`)

| Run | Frames | Coarse ranks it first | Coarse × fine | Fine ranks it first | Only coarse right | Only fine right |
|---|---|---|---|---|---|---|
| base | 159 | 148 (93.1%) | 146 | 136 (85.5%) | 12 | **0** |
| sobel5 | 155 | 143 (92.3%) | 142 | 135 (87.1%) | 8 | **0** |

The fine score has never been right where the coarse score was wrong, and the two scores are highly correlated (Spearman 0.96 on true places,
0.89–0.90 on look-alikes): they are not two independent clues, the fine score is the noisier copy. Two untested reasons: the coarse score is pooled over
2×2 cells (it averages out pixel-level noise), and the fine score is the best of several turn and scale tries inside a small window, which inflates look-alikes that line up well on one try.

**Why not pick among the 4 by the fine score** (offline replay, `results/topn_replay_output.txt`, score / % wrong, sobel5): top 4 by fine score 0.316 / 17.6%; by coarse × fine 0.413 / 13.7%;
current rule (fine + bar + crop) 0.362 / 15.9%; the coarse-rank rule actually run in this package: 0.404 / 14.3%. More candidates only give the fine score more chances to choose a look-alike.

## 7. Latency

**Smoke test, 10 images** (4 at 800–1200 m, 4 at 1200–1600 m, 2 at 1600–2000 m, random with a fixed seed, after one untimed warm-up frame; same frames and order for every configuration;
one process at a time; no time limit; live map features; `results/latency_smoke_10.txt`, `test_sets/smoke_*`):

| Configuration | Median s | Mean s | 90th pct s | Candidates checked |
|---|---|---|---|---|
| A: base CFOG, 16 candidates, fine rank (before) | 9.04 | 8.98 | 12.45 | 10.0 |
| B: sobel5, 16 candidates, fine rank | 9.50 | 9.06 | 12.45 | 10.0 |
| C: sobel5, 16 candidates, coarse rank | 9.11 | 8.85 | 12.33 | 10.0 |
| **D: sobel5, top 4, coarse rank (package)** | **6.33** | **6.63** | **8.72** | **4.0** |

Mean seconds per frame by stage: map read 1.73 / 1.74 / 1.65 / 1.65, features 0.29 / 0.29 / 0.32 / 0.27, coarse matching 1.67 / 1.67 / 1.56 / 1.56,
precise checks + refine 5.30 / 5.36 / 5.32 / **3.15** (A / B / C / D). Speed-up of D: 1.35× against A and 1.37× against B on the mean (1.43× and 1.50× on the median), about 2.3 s per frame.
sobel5 and the coarse rank cost nothing (A, B, C are within noise).

**All 182 frames** (the base and sobel5 runs of 24 Nov and the package run of 25 Nov, each the only job on the machine):

| Run | Median s | Mean s | 90th pct s | Map read | Features | Coarse matching | Precise + refine | Candidates | Total |
|---|---|---|---|---|---|---|---|---|---|
| base | 9.8 | 10.1 | 15.2 | 1.42 | 0.31 | 1.86 | 6.53 | 10.9 | 30.7 min |
| sobel5 | 9.8 | 9.9 | 14.2 | 1.40 | 0.29 | 1.78 | 6.39 | 10.9 | 29.9 min |
| **package** | **6.8** | **7.3** | **10.3** | 1.45 | 0.30 | 1.89 | **3.64** | **4.0** | **22.1 min** |

Mean speed-up 1.38× against base and 1.36× against sobel5 (median 1.44×); total time −28%.

**Why 1.35–1.4× and not 2×.** The pipeline already stops early, so the 16-candidate runs check 10.9 candidates on average, not 16. Going from 10.9 to 4 saves about 7 checks (≈ 0.4 s each, ≈ 2.9 s of the precise stage on the 182 frames, 2.2 s in the smoke test).
The other ≈ 1.7–2 s of the precise stage is fixed work per frame (the tilt refinement and the ±250 m re-check around the winner), and the map read and the coarse search (about 3.6 s) are unchanged.
Time per frame also depends on height (about 7 s below 1600 m, 11 s above), so a 10-frame average is only indicative (±~1 s).

## 8. Decomposition: what each step contributes

| Step | Score | Wrong | Within 2σ | Mean s/frame | Source |
|---|---|---|---|---|---|
| base CFOG, 16 candidates, fine rank | 0.361 | 15.9% | 80.2% | 10.1 | real run |
| + sobel5 | 0.363 | 15.9% | 80.2% | 9.9 | real run |
| + coarse rank (16 candidates) | ≈ 0.403 | ≈ 14.3% | ≈ 81.3% | ≈ 9.9 (smoke test C: 8.85 vs B: 9.06) | **estimate**: offline replay of the logged candidates, positions not refined (`results/replay_k16_coarse_rank.csv`) |
| + top 4 (the package) | 0.404 | 14.3% | 81.3% | 7.3 | real run |

So the coarse rank carries essentially all of the accuracy gain (≈ +0.040), sobel5 +0.002, and cutting to 4 candidates costs no accuracy (0.404 against the replayed 0.403) while saving the time. The middle row is an estimate; a real run of that configuration would settle it (about 30 min).

## 9. Honest limits

- **Not significant.** package − base +0.043 (points interval −0.35 … +1.23, p = 0.33); package − sobel5 +0.041 (3 better, 0 worse, p = 0.25). With 182 frames the test can only detect differences of about ±0.1 in score. The latency gain is measured and large relative to its noise; the accuracy gain is not.
- **Same frames.** The coarse rank was chosen after looking at these 182 frames (offline replays of the logged candidates), so the package run confirms the idea on the data it came from. It needs a fresh test, for example the same photos with new random start offsets, or other data.
- **Real vs replay.** The replays use each changed pick's own candidate position (not refined), so they are slightly pessimistic; the real package run uses refined answers.
- **One camera, one site; frames from one flight are not independent.** Heights are discrete clusters, so the intervals above also use altitude clusters. The 32 frames at 2000 m and above are excluded (suspect metadata).
- **Cost of 4 candidates:** the right place is lost on 6 more frames than with 16. If you can afford the time and want the most accuracy, 16 candidates with the coarse rank is estimated to score the same (0.403); the choice is about latency.
- **Wrong answers remain at 14.3%.** 16 of 26 have no right place among the 4 candidates, and 7 have none among 16: the candidate generator is the next limit. A better matcher over the top 4 could at best bring wrong down to about 8.8% (sobel5, perfect re-ranking).
- **Latency in the smoke test is from 10 frames.** The 182-frame figures agree with it (1.35× vs 1.38×), but they come from runs on different days.

## 10. Reproduce and verify

```text
python code/verify_edge.py code                    # sobel5 matches the reference CFOG (expect PASS)
cd code && pytest tests/test_area.py tests/test_dense.py -q      # expect 27 passed
# the tables in this report, from the saved predictions (no GPU needed):
python tools/package_analysis.py --run results --meta test_sets/rajasthan_182_frames_800_2000m.csv --repo code --out analysis.txt
python tools/results_tables.py results out code test_sets/rajasthan_182_frames_800_2000m.csv       # recall, ranking, σ tables
python tools/topn_replay.py results test_sets/rajasthan_182_frames_800_2000m.csv code              # the top-N replay
python tools/latency_report.py --dir results/smoke --meta test_sets/smoke_11_frames_first_is_warmup.csv     # smoke latency (folders A-D need pred.csv)
```
To re-run the latency smoke test: run configurations A–D on `test_sets/smoke_11_frames_first_is_warmup.csv` (first row = untimed warm-up), one at a time:
A `--area-topk 16 --area-rank fine`, B `--edge-ksize 5 --area-topk 16 --area-rank fine`, C `--edge-ksize 5 --area-topk 16 --area-rank coarse`, D `--edge-ksize 5 --area-topk 4 --area-rank coarse`
(plus the common flags of the preset script). Runs are deterministic: a frame run twice gives the same answer. A stopped run cannot be resumed.

## 11. Files

| Path | What |
|---|---|
| `REPORT.md` | this report |
| `code/` | the pipeline source (`ppt/`, `scripts/`, `tests/`, `requirements.txt`) = edge-kernel branch + the coarse-rank option, defaults unchanged |
| `code/run_sobel5_top4.ps1`, `.sh` | the preset (add `-Baseline` / `baseline` for the original settings) |
| `code/patches/` | `rank_topk_vs_3db4c15.patch` (the coarse-rank change), `cfog_sobel5_vs_d1981ce.patch` (sobel5 alone, for the base repo) |
| `code/cfog_reference.py`, `code/verify_edge.py` | standalone reference CFOG (numpy + OpenCV) and the check against it |
| `test_sets/` | the 182 frames with their start points; the 10-frame smoke sets |
| `results/pred_{base,sobel5,sobel5_top4}.csv` | the three real runs (with the logged candidates: lat, lon, coarse, fine, crop) |
| `results/analysis_182_frames.txt` | every table of section 4 (σ tables, paired tests, transitions, causes, timing) |
| `results/sigma_table_182_frames.csv`, `per_frame_182_frames.csv` | σ tables and per-frame errors, points and times |
| `results/recall_top_x.csv`, `ranking_quality.csv`, `topn_replay_output.txt`, `replay_k16_coarse_rank.csv` | section 6 and 8 |
| `results/latency_smoke_10.txt/.csv`, `results/smoke/A–D/` | the smoke test and its raw runs |
| `results/near_mode_500_summary_base_sobel5.csv`, `changsha_cross_check.txt` | sobel5 cross-checks (section 5) |
| `tools/` | the analysis scripts used for this report |
