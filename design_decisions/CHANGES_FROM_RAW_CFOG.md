# What changed from the RAW CFOG pipeline to this one

Baseline ("RAW CFOG") = the first commit of `ideaforge_pipeline`, **`16a6a0c`** (22 Nov 2026). Commit `d1981ce` (23 Nov) is the
same code reorganised into `ppt/{photo,maps,matching,search}`; its CFOG and decision logic are unchanged. Everything below
was measured on the data named in each row; "Rajasthan 182" = 182 real thermal frames at 800–2000 m, start point 1–5 km
off, 5 km search square (`test_sets/rajasthan_182_frames_800_2000m.csv`).

## 1. The RAW CFOG pipeline (16a6a0c)

**CFOG descriptor** (`ppt/dense.py: cfog`, GPU copy `ppt/area.py: cfog_torch`), per pixel of the flattened photo and the map:

1. brightness stretch: 1st–99th percentile of the valid pixels → 0…1, clipped; invalid pixels = median;
2. Gaussian pre-blur, σ = 1 px;
3. gradient gx, gy with the **3×3 Sobel** kernel;
4. 9 unsigned orientation channels |gx cos t + gy sin t|, t = k·20° (0–180°, so heat-vs-daylight contrast reversal still matches);
5. spatial pooling: Gaussian blur of each channel, σ = 2.5 px (3.0 px for the pooled coarse map);
6. smoothing across neighbouring orientations 0.25 / 0.5 / 0.25 (wrapping);
7. per-pixel L2 normalisation (only the edge direction counts, not the contrast);
8. invalid pixels set to 0.

Matching = zero-mean normalised cross-correlation summed over the 9 channels, computed with FFTs; positions with less than
85% of the photo on the map score −1.

**Pipeline around it (5 km mode):**

| Step | RAW behaviour |
|---|---|
| Camera | metadata intrinsics **× a learned calibration** (`config/camera_calib.json`, fitted on 263 Navi Mumbai frames: focal ×0.97, height ×1.0566, boresight (0.39, −0.96, −1.61)°, yaw harmonic) |
| Height above ground | (alt + take-off DEM − DEM ground) × calibration height scale |
| Flattening (PPT) | `rectify`: north-up, metric, undistortion in the same warp, ≤ 60° off nadir |
| Coarse search | whole square, coarse cell max(h/fx, (2R + footprint)/5000), up to 4 photo scales following the DEM, 9 turns (−12…12°), optional pooling; **16** peaks kept |
| Precise check | each peak, in coarse order, with an **early stop** (≥ 4 checks, best ≥ 0.15 and lead ≥ 0.03); window ±max(60, 3·cell + 30) m, 17 turns walked coarse-to-fine |
| Winner | **highest fine score** among candidates with fine ≥ 0.10 and crop spread ≤ max(0.5σ, 4 px), and only if it beats the runner-up by 0.03 (or ≥ 0.15 with 0.01), else a 6×6 block-agreement vote (12, 8) |
| Re-check | ±250 m around the winner, move to a clearly better spot |
| Refinement | tilt + position from block matches, **flat ground** in 5 km mode |
| Refusal | **any frame the rule above could not decide got no answer** ("no match") |
| Near mode | dense search; if not (score ≥ 0.08 and crop spread ≤ 20 m, or 2.4σ with `--crop-sigma 2.4`) → LoFTR → MatchAnything point matchers → else no answer |

## 2. Changes, in order

| # | Date | Change | Where (this folder) | Measured effect |
|---|---|---|---|---|
| 1 | 23 Nov | **Camera calibration removed.** Each photo uses only its own metadata row + the DEM: camera from `cam_fx/fy/cx/cy, cam_k1/k2/k3/p1/p2`, attitude + problem-statement mounting `R_BC_PS`, height = alt + take-off DEM − DEM ground. DEM terrain now also used in the 5 km tilt refinement. | `ppt/photo/camera.py: camera_from_meta`, `ppt/search/locate.py: frame_from_meta, height_fn, ground_z_fn` | At inference there is one photo, nothing to learn a calibration from; the Navi Mumbai calibration did not transfer to Rajasthan (RESEARCH s.47, `reports/work_log.md`). |
| 2 | 23 Nov | **Final rejection removed.** The old rule (score bar + crop + margin + block vote, near-mode gates) no longer refuses; every frame with an estimate is answered. | `ppt/search/area.py`, `ppt/search/locate.py` | Rajasthan 182, base: answer-all 0.361 vs old rule refusing 0.523 (answered 64%). The old rule did not transfer: it refused many right answers. |
| 3 | 24 Nov | **sobel5**: CFOG gradient with a separable 5×5 derivative, [−1, −2, 0, 2, 1]/8 along the axis × [1, 4, 6, 4, 1]/16 across (`cv2.getDerivKernels(…, 5, normalize=True)`), reflect-101 border, identical on CPU and GPU. Step 3 above is the only CFOG step that changed. | `ppt/matching/dense.py: deriv_kernels, _orient_channels, cfog`; `ppt/search/area.py: cfog_torch` | Far mode Rajasthan 182: 0.361 → 0.363 (n.s.). Near mode Rajasthan 500: 0.770 → 0.780 (+0.010, 95% CI +0.003…+0.019). Changsha 360: 0.397 → 0.390 (n.s.). Harmless, small precision gain near the truth. |
| 4 | 24 Nov | **Coarse rank**: the winner is the candidate with the highest **coarse** score among those that pass the score bar (fine ≥ 0.10) and the crop test; if none passes, the highest coarse score among the matched ones. The margin / strong / block-vote rules no longer pick the winner. | `ppt/search/area.py: area_fine` | The coarse score ranks the true place first on 93% of frames, the fine score on 85%, and the fine score was never right where the coarse one was wrong. Replay on Rajasthan 182: ≈ +0.040. |
| 5 | 25 Nov | **Top K = 4**: only the 4 best coarse candidates get the precise check (was 16 with early stop, ~10.9 checked). K is a flag (`--topk`). | `ppt/search/area.py: area_fine`, `scripts/run_frame.py --topk` | Rajasthan 182, sobel5 + coarse rank: 4 candidates **0.404**, 8 candidates 0.404, 16 ≈ 0.403 (replay): no accuracy cost; time per frame 9.9 → 7.3 s (1.38× faster). With the old fine-score rank, 4 candidates would lose (0.316). |
| 6 | 25 Nov | **Refusal rule from the coarse scores**: refuse a frame if the relative gap (s1 − s2)/s1 of its two best coarse peaks is ≤ **0.227** (Youden's J point on Rajasthan 182, also the points-aware choice). Alternatives by flag: absolute gap s1 − s2 ≤ 0.023, or off. | `ppt/search/reject.py`, applied in `ppt/search/locate.py: locate_area` between the coarse and the precise step | See section 3. |
| 7 | 25 Nov | **This folder (clean-up, answers unchanged)**: old safety rule deleted (margin, strong, block vote, legacy early stop, `gate_pass`/`reject_reason`); near-mode gates, lookalike rule and LoFTR/MatchAnything fallback deleted (near mode answers every estimate); edge experiments (pre-blur scale, pooling scale, multi-scale, adaptive), vignette/blob/destripe, precomputed feature map, time budget, extra candidates, DINOv2/SIFT/LoFTR modules, relief/region map prep removed; the coarse step keeps max(K, 2) peaks so s1 and s2 always exist. | whole folder | Verified identical answers to the old code: 11 Rajasthan smoke frames (5 km, DEM), 3 frames without DEM, 12 near-mode frames 100–2017 m: 0.0000 m difference, same coarse and fine scores. Full 182-frame run: `runs/rajasthan_182_this_folder/`. |

What did **not** change from RAW: flattening (PPT), CFOG steps 1, 2, 4–8, the FFT correlation, the coarse search
(window, cell size, DEM height bands, 9 turns, pooling, NMS), the precise-check window and its 17 coarse-to-fine turns,
the score bar 0.10 and crop limit, the ±250 m re-check, the block-match tilt refinement (now with DEM terrain), and
the near-mode search (two-resolution turn search, tilt refinement from 300 m up).

## 3. The refusal rule: why 0.227 and how it was validated

Statistic: s1 ≥ s2 = the best and second-best coarse CFOG peak scores of the frame. The wrong frames (> 8σ) have a small
gap because no candidate clearly wins (a look-alike scores about as well as the true place, or the scene is featureless).

- **Fit (Rajasthan 182, base CFOG, 16 candidates):** AUC of the relative gap for right (≤ 2σ) vs wrong (> 8σ) = 0.943.
  Plain Youden's J (wrong refused share − right refused share) peaks at **0.2265**; the points-aware rule (catch ≥ 80% of
  wrong frames, maximum points) lands on the same value → rounded to **0.227**.
- **Applied unchanged** (score = points / 10 / frame; refused = 0 points):

| Dataset | Pipeline that made the logs | Answer all | relgap ≤ 0.227 | Wrong answers left | Right frames refused | Best possible |
|---|---|---|---|---|---|---|
| Rajasthan 182 (fit set) | base CFOG, 16 cand., fine rank | 0.361 | 0.551 | 1 of 29 | 24 of 146 | 0.680 |
| Changsha 360 (synthetic thermal, unseen) | base CFOG, 16 cand., no DEM | 0.397 | 0.676 | 0 of 62 | 22 of 271 | 0.741 |
| Netherlands 874 (optical, unseen) | base CFOG, 16 cand., no DEM, gates off | 0.737 | 0.883 | 0 of 73 | 20 of 795 | 0.904 |
| **Rajasthan 182, this pipeline** | sobel5, top 4, coarse rank | **0.404** | **0.536** | **0 of 26** | 31 of 148 | 0.690 |

(Re-computed with `scripts/evaluate.py` from the logs in `runs/`; identical to `reports/rejection_rule_report.md`.)

**Gaps to keep in mind**
- Changsha and the Netherlands validate the *threshold*, but their logs come from the base CFOG with 16 candidates, not
  from sobel5 + top 4. Only Rajasthan has a sobel5 + top-4 run, and it is the fit set. On it the in-sample Youden point
  would be 0.195 (score 0.567) and the threshold pooled over the three datasets 0.135; 0.227 was kept for all datasets
  as decided (25 Nov).
- Refusing a frame is assumed to score 0. This has not been confirmed against the competition rules.
- The rule refuses 11–32% of frames (Rajasthan sobel5 + top 4: 59 of 182, of which 26 wrong, 31 right, 2 in between).

## 4. Score of each step on Rajasthan 182

| Configuration | Score | Wrong (> 8σ) | Mean s/frame | Source |
|---|---|---|---|---|
| base CFOG, 16 cand. (early stop), fine rank, old rule refusing (≈ RAW decision, calibration-free) | 0.523 (64% answered) | — | 10.1 | `runs/rajasthan_182_far_runs/far_r5k_800_2000_live/summary.txt` (old_score) |
| same, every frame answered (changes 1–2) | 0.361 | 15.9% | 10.1 | same |
| + sobel5 (3) | 0.363 | 15.9% | 9.9 | same |
| + coarse rank (4) | ≈ 0.403 | ≈ 14.3% | ≈ 9.9 | offline replay, `runs/rajasthan_182_sobel5_top4_package/results/replay_k16_coarse_rank.csv` |
| + top 4 (5) | 0.404 | 14.3% | 7.3 | `runs/rajasthan_182_sobel5_top4_package/results/pred_sobel5_top4.csv` |
| **+ relgap ≤ 0.227 refusal (6) = this pipeline** | **0.536** | **0%** (59 refused) | 7.3 | same logs, `scripts/evaluate.py` |

The first row is not the RAW pipeline exactly (RAW also had the camera calibration); no RAW-with-calibration run on these
182 frames exists. The RAW calibration came from Navi Mumbai and did not transfer to Rajasthan.
