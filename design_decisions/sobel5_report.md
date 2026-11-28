<!-- Copied into ideaforge_sobel5_top4_youdenStat on 25 Nov 2026 as a record. File paths inside refer to the original repo (ideaforge_pipeline) unless they point into runs/. -->

# CFOG variant "sobel5": 5×5 Sobel derivative instead of 3×3

Stage 3 edge-detection experiment, 23–24 Nov 2026. This report is self-contained: it says exactly what changes
against the base CFOG, how to apply it, how to check it, and what it did on the Rajasthan test frames.

## 1. Summary

- **The change:** in CFOG, the image gradient is taken with a **5×5 Sobel derivative** instead of the 3×3 Sobel.
  Nothing else changes. It is applied everywhere CFOG runs (photo, map, precise checks, coarse pooled features,
  CPU and GPU).
- **Near mode** (start point ≤ 50 m from the truth, 500 frames): score **0.770 → 0.780, +0.010** (95% interval
  +0.003 … +0.019). 19 frames better, 7 worse. A small but real precision gain; it never clearly loses in any
  height range (worst −0.007 at 1200–1600 m).
- **Far mode** (start point 1–5 km off, ±5 km search, 60 frames at ≥ 800 m): **no measurable difference**:
  −0.237 → −0.220, +0.017 (−0.147 … +0.185). 53 of 60 frames score the same; wrong answers 21 → 21.
- **Cost:** negligible: +1 ms per photo on the CPU, +6% on the GPU feature step of a 5000 × 5000 map window
  (+50 ms).
- **Verdict:** safe to adopt. Expect a small precision gain near the truth (+0.01), not better finding of the place in
  far mode.

## 2. What changes against the base CFOG

Base CFOG, per pixel (`ppt/matching/dense.py: cfog`, GPU copy `ppt/search/area.py: cfog_torch`):

| Step | Base | sobel5 |
|---|---|---|
| 1. brightness stretch (1st–99th percentile → 0..1; invalid pixels = median) | same | same |
| 2. Gaussian pre-blur | σ = 1 px | same |
| **3. gradient gx, gy** | **Sobel 3×3** (`cv2.Sobel(a, CV_32F, 1, 0, ksize=3)`) | **Sobel 5×5, separable**: derivative **[−1, −2, 0, 2, 1] / 8** along the axis, smoothing **[1, 4, 6, 4, 1] / 16** across it (`cv2.getDerivKernels(1, 0, 5, normalize=True)` + `cv2.sepFilter2D`) |
| 4. 9 unsigned direction channels \|gx·cos t + gy·sin t\| | same | same |
| 5. spatial pooling (Gaussian, σ 2.5 px; 3.0 px for the coarse features) | same | same |
| 6. smoothing across neighbouring directions (0.25 / 0.5 / 0.25) | same | same |
| 7. per-pixel L2 normalisation | same | same |

Notes:
- **Border handling** is reflect-101 in both (OpenCV default; torch `F.pad(mode="reflect")` on the GPU).
- **Kernel scale does not matter**: the 5×5 kernels are normalised (OpenCV's integer 5×5 Sobel divided by 128) while
  the base 3×3 Sobel is not, but step 7 divides each pixel's 9 numbers by their length, so any constant factor
  cancels.
- `cv2.sepFilter2D` is a correlation (no kernel flip), like `cv2.Sobel`. On the GPU, `F.conv2d` is also a correlation.
- What the larger kernel does: the derivative is taken over 5 pixels with extra smoothing across, so it responds to
  slightly broader edges and is less sensitive to single-pixel noise and stripes, without blurring the image first.

### The code change (CPU, `ppt/matching/dense.py`)
```python
# module level, once
_D5X = cv2.getDerivKernels(1, 0, 5, normalize=True)
_D5Y = cv2.getDerivKernels(0, 1, 5, normalize=True)
SOBEL5_X = (_D5X[0].ravel().astype(np.float32), _D5X[1].ravel().astype(np.float32))   # d/dx: (along x, along y)
SOBEL5_Y = (_D5Y[0].ravel().astype(np.float32), _D5Y[1].ravel().astype(np.float32))   # d/dy: (along x, along y)

# in cfog(), replace the two cv2.Sobel lines
    gx = cv2.sepFilter2D(a, cv2.CV_32F, *SOBEL5_X)   # base: cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.sepFilter2D(a, cv2.CV_32F, *SOBEL5_Y)   # base: cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
```

### The code change (GPU, `ppt/search/area.py: cfog_torch`)
Replace the 3×3 `sob` convolution after the pre-blur with:
```python
        from ..matching.dense import SOBEL5_X, SOBEL5_Y

        def sep(x, kx, ky):     # separable correlation, reflect-101 border (= cv2.sepFilter2D)
            rx, ry = (len(kx) - 1) // 2, (len(ky) - 1) // 2
            x = F.conv2d(F.pad(x, (rx, rx, 0, 0), mode="reflect"), torch.from_numpy(kx).to(dev).view(1, 1, 1, -1))
            return F.conv2d(F.pad(x, (0, 0, ry, ry), mode="reflect"), torch.from_numpy(ky).to(dev).view(1, 1, -1, 1))

        gx, gy = sep(t, *SOBEL5_X), sep(t, *SOBEL5_Y)
```
Both functions must change together. If only one changes, the GPU coarse search and the CPU precise checks use
different descriptors.

## 3. How to apply it

### Option A: the patch (base = commit `d1981ce`, "Reorganise repo; merge high-altitude (alt_high) work")
```
git apply --check code/cfog_sobel5.patch
git apply code/cfog_sobel5.patch
```
It touches only `ppt/matching/dense.py` (CPU) and `ppt/search/area.py` (GPU), 57 lines.

### Option B: by hand
Make the two edits in section 2. `code/cfog_reference.py` is a standalone copy of the full descriptor
(`cfog(img, mask, variant="sobel5")`) to compare against.

### Then, required
1. **Rebuild or stop using the precomputed map feature file.** The base code's feature map (`scripts/prepare_map.py
   --features` → `*.feat2.tif`) does not record which kernel built it. A feature map built with the 3×3 Sobel would
   silently be compared with 5×5 photo features in the coarse search. Rebuild it after patching, or run without
   `--feature-map` (live features, as in all tests here).
2. **Check it:** `python code/verify_patch.py <repo root> sobel5` → must print `PASS`. It compares your
   `dense.cfog` (CPU) and `cfog_torch` (GPU, if CUDA is there) with the reference on a fixed test image, at both
   pooling widths, and checks the result is not the base descriptor.
3. Optional: `python code/cfog_reference.py` prints these values (OpenCV 4.13, numpy 2.4):

   | variant | sum of all features | F[100, 150] |
   |---|---|---|
   | base | 228773.2139 | 0.17566, 0.19912, 0.28041, 0.36905, 0.42999, 0.44623, 0.41072, 0.32906, 0.2317 |
   | sobel5 | 227462.3549 | 0.16028, 0.18411, 0.271, 0.36728, 0.43507, 0.45389, 0.41836, 0.33303, 0.22535 |

**How the patch was verified (24 Nov):** applied to a clean checkout of `d1981ce`, its features were compared with
the code the tests ran on (`--edge-ksize 5`) on a real raw photo, a real 0.56 m map crop and the synthetic image, at
both pooling widths: **identical on the CPU (difference 0) and on the GPU (difference 0)**. The reference matches the
CPU exactly and the GPU to ≤ 2.5e-6 (float rounding, the same as base CPU vs base GPU).

## 4. Tests and scoring

- **Frames:** the 500 Rajasthan frames (one thermal camera, 320×256 px, fx 202.4 px, 100–2100 m).
- **Score per frame** (problem statement): σ = √(8² + (3·max(h, 100 m) / fx)²) m. Error ≤ 1σ: +10, ≤ 2σ: +6,
  ≤ 4σ: +3, ≤ 8σ: 0, beyond 8σ: −20 (wrong). Score = Σ points / (10 × frames). Every estimate is answered (no
  final rejection), so a wrong answer costs 20.
- **Paired comparison:** base and sobel5 run on the same frames with the same settings; only the kernel differs. The
  95% interval is a bootstrap over frames (10 000 resamples). Better / worse = frames whose points went up / down.
- The tests ran on the stage-3 code (no final rejection; camera calibration file removed). The kernel was the only
  difference between the base and sobel5 runs, so the **differences** carry over to the base code; the absolute
  numbers may not.

| Test | Frames | Start point | Search | Command flags (`scripts/run_frame.py`) |
|---|---|---|---|---|
| Near mode | all 500 (`test_sets/meta_s50_all.csv`) | ≤ 50 m from the truth | window around the start | `--dem data/dem_rajasthan --refine --crop-sigma 2.4 --no-fallback` |
| Far mode | 60 frames ≥ 800 m, 15 per height range (`test_sets/meta_far_s60.csv`) | truth moved 1–5 km in a random direction | ±5 km square, truth always inside | + `--area-radius 5000 --map-pyramid --area-pool 2 --area-log-cands --time-budget 0` (live map features, no time limit) |

In the tested code the variant is `--edge-ksize 5`. With the patch, run the same commands without that flag.

## 5. Results: near mode (500 frames)

| | ≤1σ | ≤2σ | ≤4σ | ≤8σ | >8σ wrong | Score | Median error |
|---|---|---|---|---|---|---|---|
| base | 54.6 | 88.4 | 99.4 | 99.4 | 0.6 (3) | 0.770 | 13.7 m |
| **sobel5** | **56.6** | **89.2** | 99.4 | 99.4 | 0.6 (3) | **0.780** | **13.2 m** |

(% of frames, cumulative.) **Δ score +0.010 (+0.003 … +0.019), 19 frames better, 7 worse.** The gain is all
precision: frames move from 1–2σ into ≤ 1σ; the 3 wrong answers (102–140 m altitude) stay wrong.

**By height**

| Height (frames) | base | sobel5 | Δ score (95% interval) | better / worse | within 2σ |
|---|---|---|---|---|---|
| 0–400 m (144) | 0.710 | 0.725 | **+0.015 (+0.003 … +0.029)** | 5 / 0 | 80.6 → 82.6 |
| 400–800 m (142) | 0.856 | 0.861 | +0.006 (−0.006 … +0.017) | 3 / 1 | 97.9 → 97.9 |
| 800–1200 m (64) | 0.797 | 0.814 | +0.017 (−0.011 … +0.048) | 5 / 2 | 96.9 → 98.4 |
| 1200–1600 m (88) | 0.887 | 0.881 | −0.007 (−0.027 … +0.014) | 2 / 4 | 98.9 → 96.6 |
| 1600–2000 m (30) | 0.530 | 0.530 | 0.000 | 0 / 0 | 76.7 → 76.7 |
| 2000–2100 m (32) | 0.503 | 0.559 | **+0.056 (+0.009 … +0.116)** | 4 / 0 | 46.9 → 53.1 |

**By image noise** (share of pixels whose 1 px gradient is dominated by noise; change in score vs base):
≤ 0.5% (257 frames) +0.016, 0.5–3% (77) +0.010, 3–10% (106) +0.012, > 10% (60) −0.018. sobel5 helps clean
frames most and costs little on noisy ones.

**Other image types** (same 500 frames, scored at the real camera's σ):

| Images | base | sobel5 | Δ score (95% interval) | better / worse |
|---|---|---|---|---|
| raw 16-bit | 0.770 | 0.780 | +0.010 (+0.003 … +0.019) | 19 / 7 |
| 8-bit display copies | 0.768 | 0.775 | +0.007 (−0.001 … +0.016) | 18 / 11 |
| 8-bit undistorted copies | 0.821 | 0.829 | +0.008 (−0.010 … +0.028) | 18 / 19 (wrong 3 → 0) |

Same direction on all three, significant only on the raw frames.

## 6. Results: far mode (60 frames ≥ 800 m, start 1–5 km off, ±5 km search)

**Height range × error in σ** (% of frames; 15 frames per range)

| Height | | ≤1σ | 1–2σ | 2–4σ | 4–8σ | >8σ wrong | within 2σ | Score |
|---|---|---|---|---|---|---|---|---|
| 800–1200 m | base | 33.3 | 53.3 | 0 | 0 | 13.3 | 86.7 | 0.387 |
| | sobel5 | 33.3 | 60.0 | 0 | 0 | 6.7 | 93.3 | 0.560 |
| 1200–1600 m | base | 60.0 | 20.0 | 0 | 0 | 20.0 | 80.0 | 0.320 |
| | sobel5 | 60.0 | 20.0 | 0 | 0 | 20.0 | 80.0 | 0.320 |
| 1600–2000 m | base | 0 | 60.0 | 20.0 | 0 | 20.0 | 60.0 | 0.020 |
| | sobel5 | 6.7 | 60.0 | 13.3 | 0 | 20.0 | 66.7 | 0.067 |
| 2000–2100 m | base | 0 | 6.7 | 6.7 | 0 | 86.7 | 6.7 | −1.673 |
| | sobel5 | 0 | 6.7 | 0 | 0 | 93.3 | 6.7 | −1.827 |
| **ALL (60)** | base | 23.3 | 35.0 | 6.7 | 0 | 35.0 | 58.3 | **−0.237** |
| | **sobel5** | 25.0 | 36.7 | 3.3 | 0 | 35.0 | 61.7 | **−0.220** |

**Paired:** Δ score **+0.017 (−0.147 … +0.185)**; 4 better, 3 worse, 53 the same. Per range: 800–1200 m +0.173,
1200–1600 m 0.000, 1600–2000 m +0.047, 2000–2100 m −0.153; all intervals include 0 (15 frames each, noisy).
The 7 frames that differ: two go from wrong to answered (883 m, 1859 m), two from answered to wrong (1854 m,
2011 m), three move one σ band. **sobel5 reshuffles which frames are wrong; it does not fix any.**

**Why answers are wrong** (truth always inside the search area): base 13 coarse misses (the right place never
became a candidate) + 8 look-alikes won; sobel5 13 + 8. The coarse search listed the right place for 66.7% (base)
and 70.0% (sobel5) of frames. At 2000–2100 m it misses 11 of 15 with either kernel. **The kernel is not what limits
far mode.**

## 7. Cost

| | Base | sobel5 |
|---|---|---|
| CFOG on the CPU, 600 × 600 px (≈ a flattened photo) | 236.1 ms | 237.0 ms |
| CFOG on the GPU, 600 × 600 px | 16.3 ms | 17.8 ms |
| CFOG on the GPU, 5000 × 5000 px map window (far mode) | 794 ms | 843 ms (+6%) |
| Far mode, whole frame (median / mean / 90th percentile) | 11.2 / 13.6 / 22.4 s | 11.7 / 12.6 / 18.6 s |

Measured on an RTX 4050 Laptop GPU. Whole-frame far-mode times are set by the number of candidates checked
precisely (about 10 at 800–1200 m, 16 above 1600 m), not by the kernel; the differences there are run-to-run load.
Near-mode whole-frame timings from these runs are not usable (laptop sleep / other jobs during some runs).

## 8. Verdict and caveats

- **Near mode: a small, consistent gain** (+0.010, interval excludes 0). Best at 0–400 m and 2000–2100 m; never
  clearly worse. It is the safest of the kernels tried (a larger pre-blur and wider pooling both lose somewhere).
- **Far mode: no measurable effect** at this sample size. The wrong answers come from the coarse search missing the
  place or a look-alike winning, which the kernel does not change.
- **Cost: negligible.**
- **Caveats:** far mode used 60 frames, enough to see effects of about ±0.15 in score, not +0.01–0.03. The bands
  above 1600 m have 30–32 frames in near mode, so one frame moves them by about 3%. All frames come from one
  thermal camera and one site.

## 9. Files in this package

| Path | What |
|---|---|
| `REPORT_sobel5.md` | this report |
| `code/cfog_sobel5.patch` | the change, against commit `d1981ce` (`ppt/matching/dense.py`, `ppt/search/area.py`) |
| `code/cfog_reference.py` | standalone CFOG (numpy + OpenCV): `cfog(img, mask, variant="base" / "sobel5" / "grad1.5")`; run it for the check values |
| `code/verify_patch.py` | `python code/verify_patch.py <repo root> sobel5` → PASS / FAIL |
| `test_sets/meta_s50_all.csv` | near-mode frames and start points (500) |
| `test_sets/meta_far_s60.csv` | far-mode frames and start points (60) |
| `results/near_mode_summary.csv` | near-mode table, base and sobel5 (raw, 8-bit, undistorted) |
| `results/near_mode_per_frame.csv` | near mode per frame, base and sobel5, raw frames |
| `results/far_mode_per_frame.csv` | far mode per frame, base and sobel5 |
| `results/far_mode_height_sigma_base.csv`, `..._sobel5.csv` | the height × σ tables |
| `results/far_mode_report.txt` | every far-mode table (all three kernels) incl. latency split |
