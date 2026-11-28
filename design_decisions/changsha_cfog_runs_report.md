<!-- Copied into ideaforge_sobel5_top4_youdenStat on 25 Nov 2026 as a record. File paths inside refer to the original repo (ideaforge_pipeline) unless they point into runs/. -->

# CFOG base vs sobel5 vs grad1.5 on the Changsha (SCC) 5 km test (24 Nov 2026)

## 1. Summary
- **Neither variant helps on this data.** On all 360 frames: base 0.397, sobel5 0.390, grad1.5 0.371 (score per frame).
  Differences against base: sobel5 −0.007 (95% interval −0.035 … +0.021), grad1.5 −0.026 (−0.062 … +0.006). Neither
  interval excludes 0, so sobel5 is "no measurable difference" and grad1.5 is "possibly slightly worse".
- 345 of 360 frames score the same under sobel5 and 338 under grad1.5. The frames that change are borderline
  1σ / 2σ / 4σ cases, plus a few wrong ↔ right swaps in both directions.
- **The kernel is not what limits this test.** 62 of 360 frames are wrong under base, and 31 of them are at 1700 m:
  one night sequence (`city5_night`, 34 frames) is 91% wrong with every kernel. Without it: base 0.621, sobel5 0.614, grad1.5 0.592.
- **Time:** no kernel cost. On the frames unaffected by machine load, median seconds per frame are 5.26 (base),
  5.34 (sobel5) and 5.29 (grad1.5). The sobel5 run's overall time (8.5 s median) is inflated by load on the
  machine during part of that run (section 6).

## 2. Setup
- **Package:** `Desktop\changsha\cfog_scc_share` (SCC synthetic high-altitude thermal views of Changsha; 320×256 8-bit,
  exactly nadir, exact height, perfect pinhole camera, fx 500.27 px; 12 places, 20 sequences). It was not modified.
- **Test:** `eval/area360_disc5k.csv`, 360 frames, 60 at each of 700, 900, 1200, 1500, 1700, 2000 m. Start point =
  truth moved a random distance within a 5 km disc (190–5004 m, median 3.5 km). Search: `--area-radius 5000`, so the
  truth is always inside the search area.
- **Settings:** exactly the package's `run_tests.sh` 5 km branch: `--refine --crop-sigma 2.4 --no-fallback --no-gates
  --calib code/alt_high/config/calib_none.json --area-radius 5000 --map-pyramid --area-log-cands`, with the 0.6 m
  package map. No time limit, live map features, flat ground (no DEM). Every frame is answered (gates off).
- **Variants:** three copies of the package's `code/alt_high`: base unchanged; sobel5 (5×5 Sobel derivative) and
  grad1.5 (1.5 px pre-blur) with the same edits as the CFOG_sobel5 / CFOG_grad1.5 packages, in the package's flat
  layout (`ppt/dense.py` CPU, `ppt/area.py` GPU). Each copy matches the reference CFOG exactly on the CPU (difference 0) and
  to ≤ 1.4e-6 on the GPU, on a test image, a real frame and a map crop (`tools/verify_flat.py`).
- **Run:** one at a time on an RTX 4050 laptop GPU, base 17:10, sobel5 17:45, grad1.5 18:32; scored with the package's
  own `eval/analyze.py` and with `tools/compare.py`.
- **Score:** σ = √(8² + (3·alt/fx)²); ≤1σ +10, ≤2σ +6, ≤4σ +3, ≤8σ 0, >8σ −20; score = mean points / 10.

## 3. Results: height × error in σ (% of frames; 60 per altitude)
**All 360 frames**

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

**Without the `city5_night` sequence** (34 frames at 1700 m; 326 frames left)

| | ≤1σ | 1–2σ | 2–4σ | 4–8σ | >8σ wrong | within 2σ | Score |
|---|---|---|---|---|---|---|---|
| base | 74.2 | 8.3 | 6.4 | 1.5 | 9.5 | 82.5 | 0.621 |
| sobel5 | 74.8 | 7.1 | 6.4 | 1.8 | 9.8 | 81.9 | 0.614 |
| grad1.5 | 73.0 | 8.0 | 7.7 | 0.9 | 10.4 | 81.0 | 0.592 |

(The 1700 m row without it has 26 frames, all ≤ 1σ for every variant.) The full per-sequence tables are in
`runs\<variant>\score_area360*.txt`; every table is in `compare.txt`.

## 4. Paired comparison with base (same frames, score difference, bootstrap 95% interval)
| Altitude | sobel5: Δ (95% interval), better / worse | grad1.5: Δ (95% interval), better / worse |
|---|---|---|
| **ALL (360)** | **−0.007 (−0.035 … +0.021), 7 / 8** | **−0.026 (−0.062 … +0.006), 8 / 14** |
| 700 m | −0.017 (−0.037 … 0.000), 0 / 3 | +0.022 (−0.045 … +0.125), 1 / 3 |
| 900 m | +0.025 (−0.112 … +0.167), 6 / 3 | −0.075 (−0.227 … +0.032), 5 / 4 |
| 1200 m | −0.050 (−0.150 … 0.000), 0 / 1 | −0.057 (−0.163 … 0.000), 0 / 2 |
| 1500 m | −0.005 (−0.015 … 0.000), 0 / 1 | −0.047 (−0.125 … +0.003), 1 / 4 |
| 1700 m | 0.000, 0 / 0 | 0.000, 0 / 0 |
| 2000 m | +0.007 (0.000 … +0.020), 1 / 0 | 0.000 (−0.020 … +0.020), 1 / 1 |

Without `city5_night`: sobel5 −0.007 (−0.040 … +0.022), grad1.5 −0.029 (−0.068 … +0.005); same pattern.
Each altitude has 60 frames, so single-altitude differences are within noise.

**Where the changes land** (sequences whose score changed; 20 sequences in total):
- sobel5 changes 15 frames: 7 better, 8 worse. Gains in the two village2 fog sequences at 900 m (+0.08, +0.05); losses on
  `city3_night` at 1200 m (−0.08) and `city1_night` at 700 m (−0.05). One frame goes from wrong to right (a 900 m
  night-fog frame, 5.9 km off under base) and two go from right to wrong (the `city3_night` frame at 1200 m and a
  900 m night-fog frame).
- grad1.5 changes 22 frames: 8 better, 14 worse. Gains on `valid_city1_day` at 700 m (+0.29, one wrong frame becomes
  right); losses on `village2_day&fog` (−0.25), `village2_night&fog` (−0.17), `city3_night` (−0.09), `city4_day` (−0.11).
- **Nothing changes at 1700 m**: the `city5_night` frames stay wrong under every kernel.

## 5. Reproducibility of base
Our base run against the base run saved in the package (`eval/check_small_map`): score 0.397 vs 0.405, within 2σ 75.3%
vs 75.6%, wrong 62 vs 61. Median change of an answer 0.03 m, 90th percentile 0.15 m; **2 frames moved more than 20 m**
(different winning candidate). That is the normal run-to-run sensitivity between machines and library versions, and
it is the size of difference to keep in mind: the 7–15 frames that differ between a variant and base are similar in number
to the frames that differ between two runs of the same base.

## 6. Time per frame (RTX 4050 laptop GPU, no time limit, 16 candidates checked on every frame)
| | Median | Mean | 90th pct | Features | Coarse matching | Precise checks |
|---|---|---|---|---|---|---|
| **Frames 0–119 and 330–359 (150 frames), not affected by load** | | | | | | |
| base | 5.26 s | 5.58 | 7.32 | 0.74 | 1.38 | 3.33 |
| sobel5 | 5.34 s | 5.83 | 7.51 | 0.78 | 1.38 | 3.53 |
| grad1.5 | 5.29 s | 5.63 | 7.42 | 0.75 | 1.40 | 3.36 |
| **All 360 frames** | | | | | | |
| base | 5.4 s | 5.7 | 6.7 | 0.60 | 1.19 | 3.78 |
| sobel5 | 8.5 s | 7.9 | 10.9 | 0.69 | 1.24 | 5.80 |
| grad1.5 | 5.4 s | 5.7 | 6.7 | 0.60 | 1.19 | 3.79 |

- **The sobel5 overall time is contaminated.** For frames 120–329 of that run the precise checks took 6.4–9.1 s per
  frame against 3.3–4.9 s for base on the same frames, while the feature step (0.69 vs 0.60 s) and the coarse step stayed
  the same. Before and after that stretch sobel5 runs at the base speed. The CPU cost of the kernel itself is the same
  as base (236 ms against 237 ms for a 600 × 600 photo, measured earlier). The most likely cause is other load on the
  laptop during roughly 18:03–18:27, but the cause was not measured. **Use the 150-frame comparison above**: sobel5
  costs about +0.1 s per frame (+1.5%), and grad1.5 about +0.03 s, both inside the noise.
- A clean timing of the full run would need sobel5 rerun alone (about 35–45 min).

## 7. Verdict
- **sobel5: no measurable effect** on the Changsha 5 km test (−0.007, interval −0.035 … +0.021), no measurable time cost.
  It sharpens some 900 m frames and loses some at 700–1200 m; none of it exceeds the base-versus-base noise (section 5).
- **grad1.5: slightly worse** (−0.026, interval −0.062 … +0.006), with more frames getting worse (14) than better (8),
  mostly at 900–1500 m, consistent with the Rajasthan far-mode result.
- **What limits this test is not the kernel:** the 1700 m `city5_night` sequence (34 frames) is 91% wrong with every
  variant, and 62 of 360 frames are wrong with base. The right place is not found there, which neither kernel changes.
- **Caveats:** the views are synthetic (exactly nadir, exact height, perfect pinhole camera) from 12 places and 20
  sequences; frames from one track are not independent, so 360 frames carry less evidence than 360 independent ones.
  The Changsha views are 8-bit renders of an orthophoto-based simulation, not real thermal frames, so this is a
  cross-check of the Rajasthan result, not a replacement for it. Differences of about ±0.03 in score cannot be
  separated from run-to-run variation. Only the 5 km mode was run (near mode was not asked for).

## 8. Files (`C:\Users\amogh\Desktop\changsha_cfog_runs\`)
| Path | What |
|---|---|
| `REPORT.md` | this report |
| `compare.txt` | every table: height × σ per variant (with and without `city5_night`), paired comparisons, the frames that differ, per sequence, latency per altitude, reproducibility |
| `runs\<variant>\pred_area360.csv`, `run_area360.log` | predictions and logs (base, sobel5, grad1.5) |
| `runs\<variant>\score_area360.txt`, `table_area360.csv` (+ `_no_city5night`) | the package's own scorer output |
| `runs\smoke_*` | the 6-frame smoke runs (one frame per altitude) |
| `code_base`, `code_sobel5`, `code_grad1.5` | the three code copies that were run |
| `tools\apply_variants.py`, `verify_flat.py`, `run_variant.sh`, `run_all.sh`, `compare.py`, `cfog_reference.py` | how the variants were made, checked, run and compared |
