<!-- Copied into ideaforge_sobel5_top4_youdenStat on 25 Nov 2026 as a record. File paths inside refer to the original repo (ideaforge_pipeline) unless they point into runs/. -->

# Stage 3 report: edge detection and vignette (23–24 Nov 2026)

**Summary (updated 24 Nov, 14:15).**
- **The test that counts** (defined 24 Nov):
  - **Only the 214 frames taken at 800 m and above.**
  - Every frame's start point is the true position moved a **random 1–5 km in a random direction**.
  - The start point is the centre of the **±2.5 km search square**.
  - **Far mode (whole-area search) only.**
  - The result is a **height range × error-in-σ table**.
  - It is running (base first, then sobel5 and grad1.5). The tables go in section 4.6.
- **Withdrawn:** the earlier 5 km numbers (75 frames, only frames with the truth inside the square, offsets 1–3.3 km). That was **not this test**.
- **Near mode (start ≤ 50 m; sections 4.2–4.5 and 4.7) is a different test.** It only shows a kernel's effect on the final position, not on finding the place from 1–5 km away. Within it:
  - grad1.5 (1.5 px pre-blur) +0.019 and sobel5 (5×5 derivative) +0.010.
  - Blur helps clean, strongly textured frames and hurts noisy, low-texture ones.
- **Approach 1 (vignette / radial "lifting" of the corner pixels)** is analysed but, by decision, not built. Section 5 covers how to detect it per frame, how to tell whether it hurts, and how to remove it. It most likely pays off at high altitude, where the coarse misses cluster.
- The offset suite is set up but not run. Nothing is committed.

## 1. State of the four items

| Item | State |
|---|---|
| 1. Remove the final rejection | **Done** (23 Nov). Every frame with an estimate is answered. The old rule's verdict is still logged (`gate_pass`, `reject_reason`), so "old_score" shows what the old rule would have scored on the same run. |
| 2. Offset tests (50 m … 10 km, 5 km × 5 km square) | **Built**: the sets are generated, plus the run and report scripts. A random 1–5 km set was added on 24 Nov. **The full suite is not run yet.** |
| 3a. Approach 1: vignette / radial correction | Analysed (sections 3 and 5). Not built: the finals camera may have no vignette, so a per-frame detection is needed first. |
| 3b. Approach 2: larger edge kernels | **Built and measured.** The setting is switchable, and the default is bit-identical to before. Near mode: 5 variants on raw frames, 4 on scaled; undistorted is base only so far, kernels finishing. 5 km square: 75 frames × 3 variants. |
| 4. Rejection strategy | Waits for stage 3. |

## 2. Tests set up

### 2.1 Offset tests (item 2)
- **Sets:** `data/test_rajasthan/meta/offsets/meta_off{50,400,1000,2000_3000,5000,10000}.csv`, all 500 frames each.
  - The start point is the true position moved by the offset in a random direction. Each frame gets the same direction in every set.
  - The start point becomes the centre of a ±2.5 km search square.
  - A start point is redrawn (up to 100 times) if the map covers less than 95% of its square. 58 frames were redrawn at 5 km and 298 at 10 km.

| Offset | 50 m | 400 m | 1 km | 2–3 km | 5 km | 10 km |
|---|---|---|---|---|---|---|
| Truth inside the square | 100% | 100% | 100% | 76.8% | 0% | 0% |

  At 5 km and 10 km a correct answer is impossible by construction. Those two sets measure how often the system then answers something wrong.
- **Run:** `python scripts/eval/run_offset_suite.py --tag v1` (all sets, hours; `--only off50,off400` for some). It uses the shipped 5 km config with `--area-radius 2500` and the precomputed feature map, and is resumable.
- **Report:** `python scripts/eval/offset_report.py --tag v1` writes `results/rajasthan/offsets/v1/summary.txt`. The table is in the alt_high style:
  - % within 1 / 2 / 4 / 8 σ (cumulative, % of all frames);
  - % beyond 8 σ (wrong);
  - % with no estimate;
  - official score;
  - "echo": the score of simply answering the start point;
  - old-rule score.

  A cause table splits the failures into outside_square, coarse_miss, not_checked, lookalike_won and near_truth_off.

### 2.2 Edge-variant tests (stage 3, approach 2)
- **Screen A, near mode:** all 500 frames, start ≤ 50 m from the truth (`meta_s50_all.csv`). Flags: `--dem data/dem_rajasthan --refine --crop-sigma 2.4 --no-fallback`.
  - This tests the edge features directly, without coarse-search look-alikes.
  - It mostly measures **precision**, not **finding**.
- **Confirm B, 5 km square** (changed 24 Nov). All 500 frames, each with its **own random start offset, uniform in 1–5 km** and a random direction. Run with `--area-radius 2500` and live pooled coarse features for every variant (a fair comparison).
  - It tests whether the coarse step finds the place.
  - The set is `data/test_rajasthan/meta/offsets/meta_off1000_5000.csv` (`make_offset_sets.py --offsets 1000-5000`): median offset 3.1 km; 115 / 122 / 134 / 129 frames per 1 km step.
  - **The truth is inside the square for only 44% of frames (222):**

    | Offset | 1–2.5 km | 2.5–3 km | 3–3.5 km | > 3.54 km |
    |---|---|---|---|---|
    | Truth inside | 100% | 56% | 18% | 0% |

  - The other 278 frames cannot be found, so any answer there is > 8σ (−20). The table therefore shows "truth in square" and "truth outside" rows, and the band tables use the inside frames.
  - The outside frames are the cases a rejection rule (stage 4) should catch.
  - The earlier 120-frame 1 km subset (`offsets_sub20/meta_off1000.csv`) is no longer used.
- **Runner:** `scripts/eval/run_edge_variants.py`, results in `results/rajasthan/edge_variants/<tag>/` (summary.txt, summary.csv, per_frame.csv). It is resumable.

### Scoring (same in every table)
σ = √(8² + (3·max(h,100)/f)²), with f = 202.4 px (cam_fx) for these frames. The median σ per altitude band is 8.9 / 12.7 / 17.6 / 22.1 / 28.7 / 30.9 m.

| Distance from truth | ≤ 1σ | ≤ 2σ | ≤ 4σ | ≤ 8σ | > 8σ | No estimate |
|---|---|---|---|---|---|---|
| Points | +10 | +6 | +3 | 0 | −20 | 0 |

Score = Σ points / (10 × frames).

## 3. Why results were bad: bottlenecks found (500 frames, read-only analysis)

| # | Problem | Evidence |
|---|---|---|
| P1 | **Texture is weak against pixel noise** at the matcher's own scale (1 px gradients) | Texture ÷ noise is 2.6 / 1.8 / 1.4 / 1.2 / 2.0 for 0–400 / 400–800 / 800–1200 / 1200–1600 / 1600–2100 m. It tracks the old answered rate (90 / 47 / 52 / 40 / 61%). The 1.42× coarser `images_undistorted` copies were answered 77% vs 60%. Share of noise-dominated pixels at 1 px: median 0.1 / 1.6 / 7.4 / 10.1 / 0.0%; at 1.5 px it is ≤ 1.7%. |
| P2 | **Vignette shading** | A fixed pattern: about 70% of the brightness variance, correlation 0.81–0.96 with the median frame. Darkest corner (bottom-left) −0.6× frame contrast. Its slope is ≥ half the texture gradient on 2% of pixels at low altitude, rising to 24% at the top. Edge detail is 20–28% lower at 35–45° off-axis. |
| P3 | **Fixed artifacts** | Dark blobs at the corners: top-left 22×43 px, bottom-left 30×73 px, bottom-right "hook" 19×45 px, top-right 12×15 px. Column stripes are 3.8–4.4× the random noise and are a fixed pattern (correlation 0.86). |
| P4 | **Corners over-weighted after flattening** | Flattening stretches the corner pixels up to 2.1× radially. Pixels beyond 40° off-axis are 26% of the photo but 38% of the template; the centre (< 25°) is 30% of the photo but 20% of the template. |

**Ruled out:**
- No extra optical blur at the edges: the fine-to-coarse detail ratio is flat with radius.
- 8-bit quantisation has no effect.

## 4. Approach 2: larger edge kernels (built; screen A results)

### 4.1 What was built
One edge setting, used everywhere CFOG runs: photo and map, CPU `cfog` and GPU `cfog_torch`, fine checks and pooled coarse features. Where it lives:
- `ppt/matching/dense.py`: `EDGE`, `set_edge`, `edge_tag`.
- `ppt/search/area.py`: the GPU copy.
- `scripts/run_frame.py`: the flags `--edge-grad / --edge-ksize / --edge-space / --edge-multi / --edge-adaptive`.
- `ppt/photo/quality.py`: the per-photo adaptive choice.
- The precomputed feature map is tagged with its edge setting and is used only when the tag matches. Otherwise the map features are computed live.
- Tests: the default is bit-identical to the original CFOG; CPU and GPU agree (< 1.5e-6) for every setting. All 62 tests pass.

| Variant | Flag | What changes |
|---|---|---|
| base | none | original: Gaussian pre-blur 1 px, Sobel 3×3, pooling 2.5 px |
| grad1.5 / grad2 / grad3 | `--edge-grad 1.5/2/3` | larger pre-blur before the gradient (the "larger kernel") |
| sobel5 | `--edge-ksize 5` | 5×5 derivative kernel |
| pool1.6 | `--edge-space 1.6` | 1.6× wider spatial pooling of the edge-direction channels |
| multi2 | `--edge-multi 2` | 1 px and 2 px edges added together (not run yet) |
| adaptive | `--edge-adaptive 0.02` | per photo, from its own noise: the smallest pre-blur (1 / 1.5 / 2 / 3 px) at which ≤ 2% of pixels are noise-dominated (not run yet) |

### 4.2 Screen A results: near mode, 500 frames, every estimate answered
Within-σ columns are cumulative % of all frames. "Δ score" is the paired difference against base on the same frames, with a bootstrap 95% interval.

| Variant | ≤1σ | ≤2σ | ≤4σ | ≤8σ | >8σ wrong | **Score** | Δ score vs base (95% CI) | Frames better / worse | Old-rule score (answered) | Median error |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 54.6 | 88.4 | 99.4 | 99.4 | 0.6 | **0.770** | — | — | 0.713 (87.4%) | 13.7 m |
| **grad1.5** | **57.6** | 88.6 | 98.8 | **99.8** | **0.2** | **0.789** | **+0.019 (+0.003 … +0.037)** | 36 / 18 | 0.714 (86.8%) | 13.2 m |
| grad2 | 55.0 | 87.8 | 98.4 | 99.8 | 0.2 | 0.775 | +0.005 (−0.019 … +0.028) | 45 / 41 | 0.681 (84.0%) | 13.6 m |
| grad3 | 52.8 | 86.4 | 97.8 | 99.6 | 0.4 | 0.756 | −0.014 (−0.039 … +0.012) | 59 / 75 | 0.627 (77.8%) | 14.3 m |
| sobel5 | 56.6 | **89.2** | 99.4 | 99.4 | 0.6 | 0.780 | +0.010 (+0.003 … +0.019) | 19 / 7 | 0.718 (87.2%) | 13.2 m |
| pool1.6 (220/500 frames) | 45.5 | 85.0 | 99.1 | 100 | 0.0 | 0.734 | −0.039 (−0.063 … −0.014) on the same 220 | 17 / 38 | 0.641 (83.6%) | 15.9 m |

**Score by altitude band.** pool1.6 is left out because it covers different frames.

| Band (frames, median σ) | base | grad1.5 | grad2 | grad3 | sobel5 |
|---|---|---|---|---|---|
| 0–400 m (144, 8.9 m) | 0.710 | 0.760 | **0.767** | 0.746 | 0.725 |
| 400–800 m (142, 12.7 m) | 0.856 | **0.865** | 0.845 | 0.838 | 0.861 |
| 800–1200 m (64, 17.6 m) | 0.797 | 0.778 | 0.761 | 0.720 | **0.814** |
| 1200–1600 m (88, 22.1 m) | **0.887** | 0.883 | 0.842 | 0.792 | 0.881 |
| 1600–2000 m (30, 28.7 m) | 0.530 | 0.530 | 0.533 | **0.633** | 0.530 |
| 2000–2100 m (32, 30.9 m) | 0.503 | **0.584** | 0.566 | 0.522 | 0.559 |

**% within 2σ by band**

| Band | base | grad1.5 | grad2 | grad3 | sobel5 |
|---|---|---|---|---|---|
| 0–400 m | 80.6 | 84.0 | 85.4 | 85.4 | 82.6 |
| 400–800 m | 97.9 | 97.2 | 97.2 | 95.8 | 97.9 |
| 800–1200 m | 96.9 | 93.8 | 93.8 | 85.9 | 98.4 |
| 1200–1600 m | 98.9 | 95.5 | 92.0 | 87.5 | 96.6 |
| 1600–2000 m | 76.7 | 76.7 | 73.3 | 80.0 | 76.7 |
| 2000–2100 m | 46.9 | 53.1 | 46.9 | 53.1 | 53.1 |

**Median error by band (m)**

| Band | base | grad1.5 | grad2 | sobel5 |
|---|---|---|---|---|
| 0–400 m | 8.4 | 7.7 | 7.6 | 8.2 |
| 400–800 m | 9.7 | 9.9 | 10.1 | 9.9 |
| 800–1200 m | 16.7 | 17.7 | 17.9 | 17.1 |
| 1200–1600 m | 17.4 | 17.0 | 18.5 | 17.0 |
| 1600–2000 m | 41.5 | 44.9 | 44.8 | 42.4 |
| 2000–2100 m | 64.4 | 60.5 | 66.5 | 59.2 |

**Wrong answers (> 8σ).**
- Base has 3. All are at 102–140 m altitude and 67–109 m off.
- grad1.5 fixes 2 of the 3. The one left (`d4a053d8…`, 140 m altitude, 93 m off) is wrong in every finished variant.
- grad2 fixes all 3 but adds a new one at 148 m.
- sobel5 has the same 3 as base.

### 4.3 What this says
1. **grad1.5 is the only clear win.** Score +0.019, and the interval excludes 0. Wrong answers drop from 3 to 1, and it costs no time (0.7 s/frame, same as base).
   - The gain is at 0–400 m (+0.050) and 2000–2100 m (+0.081).
   - There is a small loss at 800–1200 m (−0.019).
2. **sobel5 gives a small but consistent gain:** +0.010, with 19 frames better and 7 worse. It is the best variant at 800–1200 m, but it does not fix the wrong answers.
3. **More blur or more pooling hurts.**
   - grad2 is no better than base.
   - grad3 loses 0.014, and the old rule would answer only 78% of frames.
   - pool1.6 is clearly worse (−0.039). It can be dropped.
4. **The P1 hypothesis was only half right.** The bands with the weakest texture against noise (800–1600 m) did **not** gain from more blur; they lost a little.
   - In near mode those bands are already at 97–99% within 2σ with base, so noise is not what limits them there.
   - The gains came at 0–400 m, where σ is tightest (8.9 m). There a slightly smoother edge gives a cleaner, more precise peak: median error 8.4 → 7.7 m.
   - Noise is expected to matter more for *finding* in the 5 km square, which is what confirm B tests.
5. **1600–2100 m is the real weak spot, and no kernel fixes it.** Only 47–77% of frames land within 2σ, with a median error of 41–64 m against a σ of 29–31 m.
   - This is a different problem from the edge kernel. Candidates (not yet measured): map detail versus footprint at these heights, scale / altitude error, and vignette shading, which reaches up to 24% of pixels at these heights.
   - This is where approach 1 is most likely to pay off.
6. **The best kernel differs by altitude:** blur 1.5–2 px at low altitude, Sobel 5 at 800–1200 m, the original at 1200–1600 m. That is the case for the per-photo adaptive choice, which has not run yet.
   - Caution: the bands above 1600 m have only 30–32 frames, so one frame moves them by about 3%.

### 4.4 Caveats
- **Near mode measures precision, not finding.** Confirm B is needed before choosing a setting for the 5 km search.
- **Timings after about 21:50 are unreliable.**
  - One sobel5 frame took 1011 s; the laptop probably slept.
  - pool1.6 ran at 1.9 s/frame against base's 0.7 s.
  - grad1.5 and grad2 timings were taken before that and are reliable (0.7 s/frame). Re-time sobel5 before trusting its cost.
- **Base does not match the older `results/rajasthan/pred_near_raw.csv`.** The answers differ by a median of 16 m.
  - That file was made with older code, before this week's uncommitted changes (the camera-calibration removal and the rejection removal).
  - The difference is not from the edge code: `tests/test_dense.py` checks the default edge setting bit-for-bit against the original CFOG.

### 4.5 Effect by height, start offset, σ level and image noise (screen A, raw frames)
- There is one camera (320×256, fx 202.4). The template is matched at the photo's own ground pixel (altitude ÷ fx): 0.6 m at 100–200 m, 10 m at 2000 m.
  - The map is 0.56 m/px, so it is always resampled down to the photo's pixel.
  - The pre-blur in metres therefore grows with height: 1.5 px is about 1 m at 150 m and 15 m at 2000 m.

**Change in score vs base, by height** (frames in brackets; small bins are noisy)

| Height | ground px | grad1.5 | grad2 | grad3 | sobel5 |
|---|---|---|---|---|---|
| 100–200 m (61) | 0.6 m | **+0.072** | **+0.089** | +0.051 | +0.011 |
| 200–400 m (83) | 1.4 m | +0.033 | +0.033 | +0.024 | +0.017 |
| 400–600 m (49) | 2.2 m | +0.008 | 0.000 | −0.012 | +0.008 |
| 600–800 m (93) | 3.4 m | +0.010 | −0.016 | −0.020 | +0.004 |
| 800–1000 m (23) | 4.3 m | +0.017 | +0.061 | +0.061 | +0.030 |
| 1000–1200 m (41) | 5.3 m | −0.039 | **−0.090** | **−0.154** | +0.010 |
| 1200–1400 m (48) | 6.6 m | +0.010 | −0.004 | −0.054 | +0.010 |
| 1400–1600 m (40) | 7.5 m | −0.022 | **−0.095** | **−0.145** | −0.028 |
| 1800–2100 m (58) | 9.9 m | +0.045 | +0.041 | +0.050 | +0.031 |

**Start offset (0–50 m, near mode):** no trend. grad1.5 gains +0.002 to +0.034 in every 10 m bin. Larger offsets need the 5 km runs (confirm B / offset suite).

**σ level.** Blur mostly moves frames from 1–2σ into ≤ 1σ.
- **grad1.5:** 22 frames up from 1–2σ into ≤ 1σ, 7 down. ≤ 1σ goes 54.6 → 57.6%.
  - It also turns 2 of the 3 wrong answers into 4σ / 8σ answers. That is **43 of its 94 extra points**, so nearly half the gain rests on 2 frames.
- **sobel5:** gives clean moves (19 up, 7 down, no wrong-answer changes), so its +0.010 is all precision.
- **grad2:** reshuffles, with about 40 frames moving each way, for a net +0.005.
- The error quantiles in σ are almost unchanged (median 0.93σ for every variant). What changes is the ≤ 0.5σ / ≤ 1σ share, not the tail.

**Image noise — the opposite of the P1 hypothesis.** Blur helps the *clean, strongly textured* frames and hurts the *noisy, low-texture* ones.

| Noise-dominated pixels at 1 px | frames | grad1.5 | grad2 | grad3 | sobel5 |
|---|---|---|---|---|---|
| ≤ 0.5% | 257 | +0.038 | +0.038 | +0.027 | +0.016 |
| 0.5–3% | 77 | +0.010 | +0.010 | 0.000 | +0.010 |
| 3–10% | 106 | +0.014 | −0.011 | −0.037 | +0.012 |
| > 10% | 60 | **−0.045** | **−0.115** | **−0.168** | −0.018 |

The same holds within each height range. Change vs base for the quieter and noisier half of the frames in each range:

| Height range | quieter half: grad1.5 / grad2 | noisier half: grad1.5 / grad2 |
|---|---|---|
| 100–400 m | +0.071 / +0.096 | +0.028 / +0.017 |
| 400–1200 m | +0.009 / +0.007 | −0.008 / −0.044 |
| 1200–2100 m | +0.035 / +0.017 | −0.005 / −0.043 |

**What this means.**
- In near mode, a noisy frame is a low-texture frame. Its few edges are fine-scale, and blurring removes them and flattens the match peak.
- On clean frames, blur drops fine thermal detail that the satellite map does not share and keeps the shapes both share.
- **The adaptive rule as built (`--edge-adaptive`: more blur for noisier photos) points the wrong way for near mode.** It is expected to lose to fixed grad1.5. A rule worth testing instead is "more blur for clean, strongly textured photos, the original kernel for noisy ones". The 5 km search may still behave differently, so confirm B decides.
- sobel5 is the only variant that never loses much anywhere (worst −0.028).

### 4.6 Far mode, random 1–5 km start: the defined test (running)
- **Test:** `data/test_rajasthan/meta/offsets_800up/meta_off1000_5000.csv`: the **214 frames at 800 m and above** from `offsets/meta_off1000_5000.csv`.
  - The start point is the true position moved a random 1–5 km (uniform) in a random direction (median 3.2 km).
  - The search square is ±2.5 km around the start point.
  - The truth lies inside the square for 95 frames (44%): 31/64 at 800–1200 m, 40/88 at 1200–1600 m, 13/30 at 1600–2000 m, 11/32 at 2000–2100 m. Every other answer is necessarily > 8σ.
- **Run:** far mode, with live pooled coarse features for every variant and a 22 s time limit:
  `python scripts/eval/run_edge_variants.py --tag area_off1000_5000_800up --mode area --meta data/test_rajasthan/meta/offsets_800up/meta_off1000_5000.csv --variants base,sobel5,grad1.5`
- **Table:** `results/rajasthan/edge_variants/area_off1000_5000_800up/summary.txt` starts with one **height × error-in-σ** table per variant. The columns are frames, % truth inside the square, % within 1 / 2 / 4 / 8σ (cumulative), % beyond 8σ, % where the coarse step found the place, score and median error.
- **Results:** pending; added here when the run finishes.
- The withdrawn 75-frame run (`area_off1000_5000_in15/`) used a subset of the same start points. Its frames are reused in this run, not counted twice.

### 4.7 Image types (near mode, 500 frames, all scored at the real camera's σ, fx 202.4)
The same frames as three image types: raw 16-bit, the 8-bit display copies (`images_scaled`), and the 8-bit undistorted copies (`images_undistorted`, fx 142, no lens distortion). Results in `results/rajasthan/edge_variants/near500_scaled/` and `near500_undist/`.

| Image type | Variant | ≤1σ | ≤2σ | Wrong | Score | Δ vs base of the same type (95% CI) | Better / worse |
|---|---|---|---|---|---|---|---|
| raw 16-bit | base | 54.6 | 88.4 | 0.6 | 0.770 | — | — |
| raw 16-bit | grad1.5 | 57.6 | 88.6 | 0.2 | 0.789 | **+0.019 (+0.003 … +0.037)** | 36 / 18 |
| raw 16-bit | grad2 | 55.0 | 87.8 | 0.2 | 0.775 | +0.005 (−0.020 … +0.029) | 45 / 41 |
| raw 16-bit | sobel5 | 56.6 | 89.2 | 0.6 | 0.780 | **+0.010 (+0.002 … +0.018)** | 19 / 7 |
| scaled 8-bit | base | 54.2 | 88.2 | 0.6 | 0.768 | — | — |
| scaled 8-bit | grad1.5 | 55.6 | 88.0 | 0.4 | 0.775 | +0.007 (−0.008 … +0.024) | 31 / 24 |
| scaled 8-bit | grad2 | 53.8 | 88.2 | 0.2 | 0.771 | +0.003 (−0.021 … +0.028) | 49 / 45 |
| scaled 8-bit | sobel5 | 55.4 | 89.0 | 0.6 | 0.775 | +0.007 (−0.001 … +0.016) | 18 / 11 |
| undistorted 8-bit | base | 51.8 | 86.2 | 0.6 | 0.748 | — | — |
| undistorted 8-bit | grad1.5 | 53.0 | 86.2 | 0.2 | 0.762 | +0.013 (−0.011 … +0.038) | 41 / 33 |
| undistorted 8-bit | grad2 | 49.4 | 82.4 | 0.4 | 0.727 | −0.021 (−0.045 … +0.003) | 48 / 76 |
| undistorted 8-bit | sobel5 | 52.8 | 85.4 | 0.2 | 0.757 | +0.009 (−0.014 … +0.033) | 23 / 20 |

**Change vs base of the same type, by height**

| Type, variant | 0–400 m | 400–800 m | 800–1200 m | 1200–1600 m | 1600–2100 m |
|---|---|---|---|---|---|
| raw, grad1.5 | +0.049 | +0.009 | −0.019 | −0.005 | +0.042 |
| raw, sobel5 | +0.015 | +0.006 | +0.017 | −0.007 | +0.029 |
| scaled, grad1.5 | +0.053 | +0.006 | −0.016 | −0.039 | −0.010 |
| scaled, sobel5 | +0.033 | +0.006 | 0.000 | −0.024 | +0.002 |
| scaled, grad2 | +0.074 | −0.011 | −0.034 | −0.070 | +0.016 |

- **The 8-bit scaled copies match raw:** base −0.002 (−0.010 … +0.005). So 8-bit storage costs nothing, which agrees with section 3.
- **The kernel pattern repeats on scaled but is weaker.** Blur helps below 400 m (+0.05 to +0.07) and hurts at 1200–1600 m. Neither kernel's gain is significant on scaled.
- **The undistorted copies are worse with the current code:** base −0.021 (−0.043 … −0.001) against raw, losing 0.09–0.10 at 800–1600 m.
  - The old rule had answered them more often (77% vs 60%), but that was with older code (before the calibration and rejection changes).
  - Undistorting before matching is not a gain now.

## 5. Approach 1: vignette and radial "lifting" of the corner pixels (not built; suggestions)

### 5.1 What the vignette does here (measured, section 3, P2–P4)
- It darkens the corners and lowers their contrast: edge detail is 20–28% lower at 35–45° off-axis.
- Its **slope** acts as a false edge on 2% → 24% of pixels as altitude rises.
- The corners look "blurry" for two reasons, but **not** from lens blur (the detail ratio is flat with radius):
  - lower contrast;
  - the flattening stretches corner pixels up to 2.1×, and these smeared corners then fill 38% of the template.

### 5.2 What lifting the corners can and cannot fix
- **It cannot bring back detail.** CFOG normalises each pixel's edge-direction vector to length 1, so it ignores how bright or contrasty a region is.
  - Multiplying a corner by 1/gain lifts the texture *and* the noise by the same factor.
  - The corner's edge signal-to-noise stays exactly the same.
- **It does remove the false edges, and that is where the gain is.** The gradient of a vignetted frame has three parts:

  gain × (ground gradient) + brightness × (gain slope) + noise

  The middle term is the false edge. Flattening the brightness removes it, which fixes the 2–24% of pixels whose edge direction follows the shading instead of the ground.
- **The correction model matters for thermal cameras.** Thermal "vignetting" is often **additive** (heat from the lens housing or shutter) rather than a multiplicative light fall-off. Removing it with the wrong model leaves a slope behind.
  - A per-frame check tells them apart. Compare local texture contrast with local brightness across the radius.
  - If the texture contrast falls with the brightness, the vignette is multiplicative: **divide**.
  - If the contrast stays flat while the mean shifts, it is additive: **subtract**.
- **Division amplifies corner noise** by up to 1/gain. The adaptive pre-blur would then need a noise estimate per ring, not per frame.

### 5.3 Does this frame have a vignette? (per frame, from that photo only)
This works on any camera, because nothing is learned from other photos.
1. Low-pass the frame (Gaussian σ ≈ 15–20 px) so only the shading is left.
2. Fit a radial model around the principal point (cam_cx, cam_cy from that photo's metadata): B(r) = a + b·r² + c·r⁴. Add a plane term so that a real scene slope goes into the plane, not into the vignette.
3. Call it a vignette only if all of these hold:
   - the radial part explains most of the low-pass variance (R² ≳ 0.5);
   - the centre-to-corner fall-off exceeds about 0.2 × the frame's texture contrast;
   - B(r) is monotonic.

   A real scene gradient (field edge, hill shading, river) is not radially symmetric about the principal point, so it fits badly and does not trigger.
4. **A camera with no vignette gives R² ≈ 0, so nothing is changed.** This is the safety for the finals camera.

### 5.4 Is it hurting this frame?
Both checks are a few milliseconds on 320×256.
- **shade_half:** the share of pixels where the fitted shading's gradient is at least half the local texture gradient, at the CFOG pre-blur.
  - Below about 2%: leave the frame alone.
  - On these frames it is 2% at low altitude and 24% at the top.
- **Direct check:** compute CFOG with and without the fitted shading, and take the mean change (1 − cos) over the outer ring. If the change is small, leave the frame alone.

### 5.5 Ways to remove or limit it (options to test)

| # | Option | Fixes | Risk |
|---|---|---|---|
| V1 | **Radial flat-field:** divide by (or subtract) the fitted B(r), only when 5.3 and 5.4 both say so | the shading slope (P2) | corner noise goes up; the wrong model (divide vs subtract) leaves a slope |
| V2 | Remove all smooth shading: frame − low-pass (σ 20–30 px) | any smooth shading, radial or not | also removes real large-scale scene gradients |
| V3 | **Weight the template by 1/stretch** so each photo pixel counts once | the over-weighted, smeared corners (P4) | fewer effective pixels; the footprint is already small at low altitude |
| V4 | **Crop:** drop pixels beyond 35° / 40° / 45° off-axis | corners entirely (P2 + P4) | throws away real texture; smaller footprint means more look-alikes |
| V5 | Mask the fixed blobs, found per frame as dark, sharp-edged blobs touching the border | the 4 corner artifacts (P3) | low |
| V6 | Destripe: subtract each column's high-pass mean, per frame | column stripes (P3) | may slightly weaken real north–south straight features |
| V7 | Radial pre-blur: a larger CFOG pre-blur only in the corners | low corner signal-to-noise | ties approach 1 to approach 2 |

**Built (24 Nov, not yet run):**
- `ppt/photo/vignette.py` implements V1 (radial flat-field behind the per-photo detect and hurt checks of 5.3 and 5.4;
  divide or subtract chosen per photo), V4 (`crop_mask`), V5 (`blob_mask`) and V6 (`destripe`).
- `ppt/photo/rectify.py` gains an optional per-photo mask, so masked pixels are ignored when matching.
- Flags: `--vignette off|auto|force`, `--vignette-model`, `--crop-deg`, `--blob-mask`, `--destripe`. Everything is off
  by default, so photos are used exactly as before.
- Test variants in `run_edge_variants.py`: `vig_auto`, `vig_force`, `crop40`, `vig_auto_sobel5`.
- **The test:** far mode on the 214 frames at 800 m and above, each starting a random 1–5 km off:
  `python scripts/eval/run_edge_variants.py --tag area_off1000_5000_800up --mode area --meta data/test_rajasthan/meta/offsets_800up/meta_off1000_5000.csv --variants base,vig_auto,vig_force,crop40`
- Output:
  - a height × error-in-σ table per variant;
  - the paired change vs base per height range;
  - how many frames per height the detector corrected.

**Suggested order:**
1. V1 + V5, behind the detect and hurt checks.
2. Then V3.
3. V4 as the simple cropping baseline.

**How to test:**
- Add each option as a `run_frame.py` flag and a variant in `run_edge_variants.py`, then run screen A and confirm B as before. Also report how many frames the detector flags per altitude band.
- Run a **no-vignette safety test.** Take the same frames with their vignette removed and check two things:
  - the detector says "no vignette";
  - the results do not change.

  This stands in for a finals camera without a vignette.

## 6. What is left

| Step | Time | Command |
|---|---|---|
| Undistorted-copy kernels (grad1.5, grad2, sobel5) | running when written, ~15 min | runs by itself (`--tag near500_undist`) |
| Screen A leftovers: `multi2`, `adaptive`. `adaptive` is expected to lose (section 4.5); `pool1.6` is dropped. | ~10 min | `python scripts/eval/run_edge_variants.py --tag near500 --mode near --meta data/test_rajasthan/meta/meta_s50_all.csv --variants base,grad1.5,grad2,grad3,sobel5,multi2,adaptive` |
| **Far mode, 214 frames ≥ 800 m, random 1–5 km start: the defined test.** base, then sobel5, then grad1.5 | running; ~35 min per variant (45–51 frames each already done) | `python scripts/eval/run_edge_variants.py --tag area_off1000_5000_800up --mode area --meta data/test_rajasthan/meta/offsets_800up/meta_off1000_5000.csv --variants base,sobel5,grad1.5` (resumes) |
| Kernel split: original kernel in the coarse search, 1.5 px / Sobel 5 only in the final precise step (idea; only worth it if the far-mode test shows a kernel effect) | needs code | — |
| Offset suite on the current logic (item 2) | hours | `python scripts/eval/run_offset_suite.py --tag v1` |
| Decide which approach 1 options (V1–V7) to build | — | — |

**Where the results are**, all in `results/rajasthan/edge_variants/` (each folder has summary.txt, summary.csv, per_frame.csv, pred_*.csv, run_*.log):

| Folder | What |
|---|---|
| `near500/` | raw, near mode |
| `near500_scaled/` | 8-bit scaled copies, near mode |
| `near500_undist/` | undistorted copies, near mode |
| `area_off1000_5000_800up/` | **far mode, 214 frames ≥ 800 m, random 1–5 km start (the defined test)** |
| `area_off1000_5000/` | stopped part-way: the same test on all heights |
| `area_off1000_5000_in15/` | withdrawn: 75 frames, truth inside the square only |
