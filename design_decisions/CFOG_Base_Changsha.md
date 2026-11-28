# CFOG geo-localisation at 700–2000 m on synthetic SCC (Changsha) thermal views

**Pipeline:** `alt_high` (CFOG + FFT matching), code unchanged · **Date:** 2026-11-23 · **Hardware:** RTX 2080 Ti, local

---

## 1. Summary

The `alt_high` pipeline was run on 360 synthetic high-altitude thermal views of Changsha (700–2000 m, 60 per altitude, 12 places) in both
search modes, with no calibration, no training and all answer/refuse gates switched off.

| Mode | Start point error | Score / frame | Within 2σ | Wrong (> 8σ) | Median error |
|---|---|---|---|---|---|
| Near search | 300–1000 m (median 623 m) | **0.47** | 76.4 % | 14.4 % | 6.0 m |
| 5 km search | up to 5 km (median 3.5 km) | **0.39** | 74.7 % | 17.2 % | 6.0 m |
| Near, without `city5_night` | | **0.69** | 83.4 % | 6.7 % | 5.5 m |
| 5 km, without `city5_night` | | **0.62** | 81.9 % | 9.5 % | 5.7 m |

Returning the start point unchanged scores **−2.00** in both modes, so every positive point comes from real matching.

Key findings:

1. **There is no altitude-related breakdown.** Scores at 2000 m (0.82) are among the best. This differs from Pokaran, where 2000–2100 m failed.
2. **One sequence causes about half of all wrong answers.** `train_changsha_city5_300_ortho_night` (1700 m) is wrong on 88–91 % of its frames. The dataset generator had already flagged it as poor quality. The other two 1700 m sequences are 100 % correct.
3. **Failures follow data quality, not altitude:** night+fog footage, views with few valid pixels, and sequences whose rendered positions appear offset.
4. **The 5 km search finds the right area for 86 % of frames.** Most of its wrong answers are search misses, not wrong picks.
5. **Both modes are fast:** 1.6 s per frame (near) and 4.8 s per frame (5 km).

The results are **optimistic and only indicative.** The views are rendered, which means perfectly straight down, at an exact altitude, with an ideal camera. They also cover only 12 places.

---

## 2. Rules followed

From `alt_high_code_and_results/AGENT_PROMPT.md`:

- The true position is used only to build the wrong start points and to score. It is never given to the matcher.
- No learned calibration (`config/calib_none.json` = `{}`) and no training.
- `--no-gates`: every frame gets an answer, and nothing is hidden as "no match".
- 10–20 frames were run and checked before the full set (section 6).
- No user data or earlier results were overwritten. All outputs are new files under `scc_eval/`.

---

## 3. Data

### 3.1 What the dataset is

`scc_by_alt` is a **synthetic** dataset made from the SCC Thermal-UAV dataset (Changsha, China). The original thermal frames were flown at about 300 m. They were stitched into mosaics, and new straight-down views were rendered from them at six simulated altitudes. A sensor model was applied to each view: added noise, giving 0.98 SSIM against a geometry-only render.

- Image: 1280 × 1024, 8-bit gray, with a validity mask (pixels the mosaic didn't cover are 0).
- Download: Google split the Drive folder into 6 zips. They were merged with hard links into `/home/aero/cfog_scc/scc_by_alt/`, giving 21,994 files with no duplicates. All images, masks and `ideal/` files listed in the metadata are present. Only the optional `car_*` folders are partly absent.

### 3.2 Places and sequences

12 places (7 cities, 5 villages), 20 sequences, 5,965 views. Each place appears at **one** altitude only, so altitude and place are confounded.

| Altitude | Place | Sequence (split, condition) | Views | Whole footprint on map | Median valid pixels |
|---|---|---|---|---|---|
| 700 m | city1 | test, day | 217 | 213 | 87 % |
| | city1 | test, night | 451 | 445 | 100 % |
| | city1 | valid, day | 237 | 233 | 85 % |
| | village1 | test, day | 428 | 428 | 95 % |
| | village1 | test, night | 81 | 81 | 97 % |
| 900 m | city2 | train, day | 410 | 410 | 82 % |
| | city2 | train, night | 396 | 396 | 76 % |
| | village2 | train, day | 360 | 360 | 96 % |
| | village2 | train, day+fog | 265 | 265 | 71 % |
| | village2 | train, night | 29 | 29 | 35 % |
| | village2 | train, night+fog | 626 | 449 | 93 % |
| 1200 m | city3 | train, night | 473 | 473 | 84 % |
| | village3 | train, day | 215 | 203 | 75 % |
| 1500 m | city4 | train, day | 216 | 216 | 50 % |
| | village4 | train, night | 262 | 212 | 73 % |
| 1700 m | city5 | train, night | 441 | 440 | 48 % |
| | village5 | valid, day | 156 | 130 | 61 % |
| | village5 | valid, night | 136 | 136 | 59 % |
| 2000 m | city6 | train, day | 382 | 382 | 58 % |
| | city7 | valid, night | 184 | 109 | 58 % |
| **Total** | | | **5,965** | **5,610** | |

"city1" appears under both the test and valid splits. It is counted as one place here; if those are different flights over different areas, there are 13 places.

### 3.3 Reference map

- `ref-007.tif` is the SCC dataset's `ref.tif`: a colour (RGB) orthophoto at 0.3 m per pixel, in EPSG:32649 (UTM 49N). It is 40961 × 27770 px, covering 12.3 × 8.3 km. A header check confirmed the file is complete.
- Pre-shrunk gray copies were built with `prepare_map.py` (×2 / ×4 / ×8) into `/home/aero/cfog_scc/ppt_derived/`.
- **No DEM was used.** None for Changsha exists locally. It isn't needed for these views, which are rendered flat at an exact height above ground. Ground height in the area is 12–64 m.

### 3.4 Conversion to the pipeline format (`convert_scc.py`)

| Column | Source |
|---|---|
| image | view downscaled ×4 to **320 × 256** (the real camera size); averaged over valid pixels only; pixels < 99 % valid set to 0; real 0-valued pixels set to 1 |
| `lat_gtruth`, `lon_gtruth` | `meta.jsonl` lat/lon (the view is centred on it) |
| `lat_gtruth_csv`, `lon_gtruth_csv` | `Thermal_info.csv` lat/lon (second truth source, see section 8) |
| `alt` | `target_alt_m` (height above ground of the render) |
| `yaw` | `yaw_deg` **+ 180°** (checked in section 6.1) |
| `pitch`, `roll` | 0. The views are exactly straight down. `Thermal_info.csv`'s −90 / 180 values follow DJI's gimbal convention and must not be passed in. |
| `cam_fx`, `cam_fy` | target altitude ÷ ground pixel size ÷ 4 = **500.27 px** (from 12 mm lens / 5.9968 µm pixel = 2001.07 px at full size) |
| `cam_cx`, `cam_cy` | 159.5, 127.5; distortion 0 |
| `alt_takeoff_pt_dem` | empty (the pipeline then uses `alt` as the height) |

### 3.5 Scoring tolerance

σ = √(8² + (3 · alt / fx)²) with fx = 500.27 px. The table also shows what full resolution (fx = 2001 px) would give.

| Altitude | 700 m | 900 m | 1200 m | 1500 m | 1700 m | 2000 m |
|---|---|---|---|---|---|---|
| 1σ (320 × 256) | 9.0 m | 9.7 m | 10.8 m | 12.0 m | 13.0 m | 14.4 m |
| 8σ (wrong beyond) | 72 m | 77 m | 86 m | 96 m | 104 m | 115 m |
| 1σ at full 1280 px | 8.1 m | 8.2 m | 8.3 m | 8.3 m | 8.4 m | 8.5 m |

Points per frame: ≤ 1σ +10, 1–2σ +6, 2–4σ +3, 4–8σ 0, > 8σ −20. Score = points ÷ (10 × frames).

---

## 4. Test design

- **Frames:** 60 per altitude, chosen at random with a fixed seed (`make_eval_meta.py`) from the 5,610 views whose whole footprint is on the map. That gives **360 frames from 20 sequences and 12 places.** The **same 360 frames** were used in both modes.
- **Wrong start point:** the organisers' start point equals the truth, so it was moved away by much more than the 8σ limit.

| Mode | Test file | Offset rule | Offsets used (min / p10 / median / p90 / max) | Search |
|---|---|---|---|---|
| Near | `eval/near360_off300_1000.csv` | ring 300–1000 m, random direction | 302 / 362 / 623 / 916 / 1001 m | ± 1200 m around the start point |
| 5 km | `eval/area360_disc5k.csv` | uniform over a 5 km disc | 190 / 1617 / 3494 / 4784 / 5009 m | whole 5 km circle: coarse GPU pass, 16 candidates, precise checks |

- **Flags:** `--calib calib_none.json --refine --crop-sigma 2.4 --no-fallback --no-gates`. The 5 km mode adds `--area-radius 5000 --map-pyramid --area-log-cands`.
- **Single photo scale:** the Pokaran "scalebands" option (+4 % scale) was **not** used, because these views are rendered at the exact height.

---

## 5. Results

### 5.1 Overall

| Set | Mode | Frames | ≤ 1σ | ≤ 2σ | ≤ 4σ | ≤ 8σ | > 8σ wrong | Score | Echo baseline | Median error |
|---|---|---|---|---|---|---|---|---|---|---|
| all frames | near | 360 | 68.9 % | 76.4 % | 84.2 % | 85.6 % | 14.4 % | **0.47** | −2.00 | 6.0 m |
| all frames | 5 km | 360 | 67.8 % | 74.7 % | 81.1 % | 82.8 % | 17.2 % | **0.39** | −2.00 | 6.0 m |
| without city5_night | near | 326 | 75.2 % | 83.4 % | 91.7 % | 93.3 % | 6.7 % | **0.69** | −2.00 | 5.5 m |
| without city5_night | 5 km | 326 | 74.2 % | 81.9 % | 88.7 % | 90.5 % | 9.5 % | **0.62** | −2.00 | 5.7 m |

Answers are mostly either good or far off. Only 1.4–1.7 % of frames land between 4σ and 8σ.

### 5.2 Per altitude (all frames)

| Altitude | Frames | Near: ≤ 1σ | ≤ 2σ | wrong | score | median err | 5 km: ≤ 1σ | ≤ 2σ | wrong | score | median err |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 700 m | 60 | 71.7 % | 85.0 % | 5.0 % | 0.73 | 4.3 m | 71.7 % | 83.3 % | 6.7 % | 0.68 | 4.3 m |
| 900 m | 60 | 55.0 % | 68.3 % | 11.7 % | 0.45 | 8.0 m | 50.0 % | 61.7 % | 20.0 % | 0.21 | 9.9 m |
| 1200 m | 60 | 80.0 % | 83.3 % | 5.0 % | 0.76 | 5.3 m | 80.0 % | 83.3 % | 10.0 % | 0.64 | 5.4 m |
| 1500 m | 60 | 71.7 % | 78.3 % | 10.0 % | 0.57 | 6.0 m | 71.7 % | 78.3 % | 10.0 % | 0.57 | 6.4 m |
| 1700 m | 60 | 48.3 % | 48.3 % | **50.0 %** | **−0.51** | 71.0 m | 46.7 % | 46.7 % | **51.7 %** | **−0.56** | 125 m |
| 2000 m | 60 | 86.7 % | 95.0 % | 5.0 % | **0.82** | 6.1 m | 86.7 % | 95.0 % | 5.0 % | **0.82** | 6.0 m |

Without `city5_night`, 1700 m has 26 frames that are **100 % within 1σ, score 1.00** in both modes (median error 3.2 m).

### 5.3 Per sequence

| Altitude | Sequence | Frames | Near: ≤ 1σ | ≤ 2σ | wrong | score | median err | 5 km: wrong | score |
|---|---|---|---|---|---|---|---|---|---|
| 700 | city1 test day | 12 | 100 % | 100 % | 0 % | 1.00 | 4.5 m | 0 % | 0.97 |
| 700 | city1 test night | 13 | 38 % | 69 % | 15 % | 0.31 | 10.2 m | 15 % | 0.34 |
| 700 | city1 valid day | 8 | 0 % | 50 % | 0 % | 0.45 | 18.9 m | 13 % | 0.12 |
| 700 | village1 test day | 22 | 95 % | 95 % | 5 % | 0.86 | 2.3 m | 5 % | 0.86 |
| 700 | village1 test night | 5 | 100 % | 100 % | 0 % | 1.00 | 3.6 m | 0 % | 1.00 |
| 900 | city2 day | 13 | 92 % | 92 % | 0 % | 0.92 | 5.4 m | 0 % | 0.92 |
| 900 | city2 night | 11 | 64 % | 64 % | 18 % | 0.33 | 5.9 m | 36 % | −0.15 |
| 900 | village2 day | 11 | 64 % | 91 % | 9 % | 0.62 | 7.7 m | 18 % | 0.35 |
| 900 | village2 day+fog | 9 | 44 % | 78 % | 11 % | 0.46 | 10.2 m | 11 % | 0.42 |
| 900 | village2 night | 1 | 100 % | 100 % | 0 % | 1.00 | 3.7 m | 0 % | 1.00 |
| 900 | village2 night+fog | 15 | 13 % | 27 % | 20 % | −0.03 | 27.3 m | 33 % | −0.40 |
| 1200 | city3 night | 40 | 70 % | 75 % | 8 % | 0.63 | 6.7 m | 15 % | 0.46 |
| 1200 | village3 day | 20 | 100 % | 100 % | 0 % | 1.00 | 2.8 m | 0 % | 1.00 |
| 1500 | city4 day | 22 | 23 % | 41 % | 27 % | −0.17 | 26.8 m | 27 % | −0.17 |
| 1500 | village4 night | 38 | 100 % | 100 % | 0 % | 1.00 | 4.8 m | 0 % | 1.00 |
| 1700 | **city5 night** | 34 | 9 % | 9 % | **88 %** | **−1.67** | 418 m | **91 %** | **−1.76** |
| 1700 | village5 valid day | 14 | 100 % | 100 % | 0 % | 1.00 | 2.9 m | 0 % | 1.00 |
| 1700 | village5 valid night | 12 | 100 % | 100 % | 0 % | 1.00 | 4.0 m | 0 % | 1.00 |
| 2000 | city6 day | 49 | 84 % | 94 % | 6 % | 0.78 | 6.1 m | 6 % | 0.78 |
| 2000 | city7 valid night | 11 | 100 % | 100 % | 0 % | 1.00 | 4.7 m | 0 % | 1.00 |

10 of the 20 sequences score 1.00 or close to it in both modes.

### 5.4 By light / weather condition (without city5_night)

| Condition | Frames | Near: ≤ 1σ | ≤ 2σ | wrong | score | 5 km: ≤ 1σ | wrong | score |
|---|---|---|---|---|---|---|---|---|
| day | 171 | 77.2 % | 86.5 % | 6.4 % | 0.71 | 76.0 % | 7.6 % | 0.68 |
| night | 131 | 81.7 % | 86.3 % | 5.3 % | **0.76** | 81.7 % | 9.2 % | 0.67 |
| day + fog | 9 | 44.4 % | 77.8 % | 11.1 % | 0.46 | 44.4 % | 11.1 % | 0.42 |
| night + fog | 15 | 13.3 % | 26.7 % | 20.0 % | **−0.03** | 6.7 % | 33.3 % | **−0.40** |

Night thermal footage is not harder than day once the one bad sequence is removed. With city5_night included, night falls to a score of 0.26 (near). **Fog is the clear weakness**, though based on only 24 frames.

### 5.5 By share of valid pixels in the view (without city5_night)

| Valid pixels | Frames | Near: ≤ 1σ | wrong | score | 5 km: wrong | score |
|---|---|---|---|---|---|---|
| < 40 % | 32 | 68.8 % | 21.9 % | 0.28 | 25.0 % | 0.18 |
| 40–60 % | 68 | 73.5 % | 7.4 % | 0.66 | 7.4 % | 0.65 |
| 60–80 % | 102 | 75.5 % | 6.9 % | 0.69 | 10.8 % | 0.60 |
| ≥ 80 % | 124 | 77.4 % | 2.4 % | **0.82** | 5.6 % | 0.73 |

Views with less than 40 % valid pixels are wrong 3–9 times as often as nearly full views. Across all frames, wrong answers have a median of 47 % valid pixels against 72 % for right ones. Their match score is also lower: median 0.23 vs 0.46 (near).

### 5.6 Near vs 5 km on the same frames

| | Frames |
|---|---|
| right (≤ 8σ) in both modes | 298 |
| right in near only | 10 |
| right in 5 km only | 0 |
| wrong in both | 52 |

The 5 km search never fixes a frame that near search gets wrong. It loses 10 frames to look-alikes or search misses over the larger area. Frames that fail in near mode fail even when the right place is within 1 km, so those failures are about matching, not search range.

### 5.7 5 km mode: search vs decision

- The true place was among the 16 candidates checked for **86 %** of frames.
- Of the 62 wrong answers:
  - **49 were search misses**: the true place was never a candidate. 29 of these come from city5_night.
  - **13 were wrong picks**: the true place was a candidate, but a look-alike scored higher.
- So the search step causes most errors. A larger candidate list or better coarse matching would help more than a better final decision.

### 5.8 Speed (RTX 2080 Ti, local)

| Mode | Median | p90 | Max |
|---|---|---|---|
| Near (± 1200 m) | 1.6 s | 1.8 s | 3.4 s |
| 5 km | 4.8 s | 5.9 s | 7.5 s |

Both are well inside the 30 s per-frame budget on this GPU. Jetson timing has not been measured.

---

## 6. Checks run before the full tests

### 6.1 Heading (yaw) convention

The 12 test frames (2 per altitude) were run starting **at** the true position (± 70 m search) with four heading conventions:

| Yaw given to the pipeline | Score | Median error | Wrong |
|---|---|---|---|
| `yaw_deg` (as given) | −0.28 | 69.4 m | 2 |
| −`yaw_deg` | 0.47 | 9.3 m | 1 |
| 180 − `yaw_deg` | −0.48 | 64.3 m | 4 |
| **`yaw_deg` + 180** | **0.83** | **5.2 m** | **0** |

Negating the yaw only worked for frames heading about ±90°, where negating and adding 180° give the same angle. **+180° matched all 12 frames, with match scores 0.30–0.66,** and is used throughout.

### 6.2 First small test (18 frames, near mode)

3 frames per altitude, start 300–1000 m off. Score 0.606, 14/18 within 1σ, 2 wrong (one from city5_night, one from city2_day). Echo baseline −2.00. This matched the later full run and cleared the way for it.

---

## 7. Why frames fail

1. **One bad sequence, city5_night (1700 m).** 30 of 34 frames are wrong in near mode and 31 of 34 in 5 km mode. The dataset generator's own feature-match self-check passes only 22 % of this sequence's views, against 79–97 % for the others. Its views are also small, with a median of 48 % valid pixels. This is a dataset problem: the other 1700 m sequences score 100 %.
2. **Sequences whose positions look offset.** On frames that are *right*, some sequences show a consistent error in the same direction:

   | Sequence | Mean offset of right answers (N, E) | Size |
   |---|---|---|
   | city4 day (1500 m) | +18.0, +8.0 m | 19.7 m |
   | village2 night+fog (900 m) | −8.7, +5.1 m | 10.1 m |
   | city1 test night (700 m) | +6.9, −1.8 m | 7.2 m |
   | 13 of the other 17 sequences | | ≤ 3.5 m |

   A consistent offset within one sequence is more likely an error in that sequence's mosaic georeferencing than a matcher error. This is not verified. It would push otherwise correct answers from +10 to +6 or +3 points.
3. **Fog.** Night+fog: 13 % within 1σ. Day+fog: 44 %. Fog blurs the thermal edges that CFOG relies on.
4. **Little valid image.** Below 40 % valid pixels, 22–25 % of answers are wrong.
5. **Data split:** train sequences score 0.24–0.34 and test/valid 0.77–0.90. This reflects which places fall in each split (city4 and city5 are both train), not training, since nothing was trained.

---

## 8. Which truth source is right

`meta.jsonl` and `Thermal_info.csv` give positions that differ by a **constant 3.6 m**. The difference points along each view's own image axis, not a fixed compass direction. Scored against each:

| Truth | Near: median error (frames < 4σ) | mean bias N / E | 5 km: median error | Score near / 5 km |
|---|---|---|---|---|
| `meta.jsonl` | 4.95 m | +0.45 / −0.67 m | 4.80 m | 0.468 / 0.394 |
| `Thermal_info.csv` | **4.03 m** | +0.57 / −0.61 m | **4.01 m** | 0.47 / 0.40 |

`Thermal_info.csv` fits about 1 m better on median error. Scores are equal within 0.01, so the choice doesn't change any conclusion. The tables in this report use `meta.jsonl`.

---

## 9. Comparison with Pokaran (desert, real flights)

| | Pokaran (real, `alt_high` README) | Changsha SCC (synthetic, this report) |
|---|---|---|
| Frames / places | 186 (5 km) and 60 (near) / ~9 places on one track | 360 / 12 places |
| Map | Cartosat 2.24 m, gray | SCC orthophoto 0.3 m, RGB |
| Near score (all frames) | 0.34 | **0.47** |
| 5 km score (all frames) | 0.03 | **0.39** |
| 5 km within 2σ (all / without breaking set) | 68.3 % / 79.9 % | 74.7 % / 81.9 % |
| Breaking set | 2000–2100 m altitude band | one sequence (city5_night), not an altitude |
| Main error source | photo scale (+2–4 %), attitude noise, featureless terrain | data quality (bad sequence, fog, few valid pixels, offset sequences) |

These two are **not** a fair comparison. The Changsha views have no attitude or scale error and come with a much sharper map, and the tolerance σ differs (fx 202 vs 500 px).

---

## 10. Caveats

- **The views are synthetic.** They are exactly straight down, at an exact height, with an ideal pinhole camera. The two error sources that dominated real Pokaran flights (attitude noise and scale error) are absent, so real flights over the same area will score lower.
- **The results are only indicative.** There are 12 places, each place appears at one altitude, and frames from one sequence are not independent, so differences between altitudes are partly differences between places.
- **Many 5 km searches go past the map edge.** The map is only 12.3 × 8.3 km, which limits the area searched for frames near the border.
- **Gates were off.** The scores show what the matcher finds, not what a submission with answer/refuse gates would score. `eval_pred.py --gates near|area` can apply the shipped gates offline.
- **Small subgroups.** The fog conclusions rest on 24 frames, and some sequences contribute only 1–8 frames.

---

## 11. Suggested next steps

1. **Exclude or repair city5_night.** Check its stitching or remove it from future test sets. Treat city4_day and village2_night+fog the same way after checking their georeferencing against the map.
2. **Test the answer/refuse gates offline** (`eval_pred.py --gates near|area`) to see how many of the 52–62 wrong answers they would refuse, and at what cost.
3. **Improve 5 km recall:** a larger candidate list (`--area-topk`), since 49 of 62 errors are search misses.
4. **Add low-pixel-validity handling** (e.g. lower confidence when < 40 % valid), and treat fog separately.
5. **For real flights over Changsha,** fetch the DEM (`fetch_dem.py`, Copernicus N28 E112/E113) and re-check the scale. The synthetic set cannot test either.
6. **Settle the truth source** with the dataset author (`meta.jsonl` vs `Thermal_info.csv`, 3.6 m).

---

## 12. Files

All under `/home/aero/cfog_scc/`:

| Path | Content |
|---|---|
| `scc_by_alt/` | merged dataset (hard links to the 6 download parts, which are kept) |
| `ref-007.tif`, `ppt_derived/ref-007.x{2,4,8}.tif` | reference map and its pre-shrunk copies |
| `scc_eval/convert_scc.py` | converter (header lists every column's source) |
| `scc_eval/metadata.csv`, `metadata_onmap.csv`, `frames320/` | converted metadata (5,965 / 5,610 rows) and 320 × 256 frames |
| `scc_eval/runs/` | yaw-convention check (section 6.1) |
| `scc_eval/eval/near18_*`, `pred_near18.*` | first 18-frame test |
| `scc_eval/eval/near360_off300_1000.csv`, `area360_disc5k.csv` | test sets (with start offsets) |
| `scc_eval/eval/pred_near360.csv/.log`, `pred_area360.csv/.log` | predictions and run logs (5 km: candidate lists in `cands`) |
| `scc_eval/eval/table_*.csv` | result tables (all frames / without city5_night) |
| `scc_eval/eval/analyze.py`, `run_both.sh` | scoring script and the exact run commands |
| `scc_eval/REPORT.md` | earlier short summary |
