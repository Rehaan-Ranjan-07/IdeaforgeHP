# Report: Rajasthan runs (182 frames at 800–2000 m, 108 frames at 500–800 m), sobel5 CFOG + top 4 + relgap refusal

26 Nov 2026. Run folder: `runs/rajasthan_182_this_folder/` (`pred.csv`, `run.log`, `evaluation/`, `sigma_table.md`, `sigma_comparison.md`).
Setting: Rajasthan far mode, start point 1–5 km off, whole-area search ±5 km, 182 frames at 807–1974 m, one thermal camera
(320×256 px, fx 202.4 px), RTX 4050 Laptop GPU. Configuration: CFOG with the 5×5 Sobel gradient (`--edge-ksize 5`), the 4 best coarse
candidates get the fine check (`--area-topk 4`), the winner is the one with the highest coarse score (`--area-rank coarse`), and a
refusal rule `relgap <= 0.227` withholds low-confidence answers. DEM-based flattening, ±250 m re-check on the winner.

> Sections 1–8 are the 800–2000 m run. The 500–800 m run (108 frames) is section 9, the 100–500 m run (178 frames) is section 12; section 11 is the 250 m altitude table over all runs and section 13 lists the frames the rule gets wrong.

## 1. Result

| | Answer every frame | With the refusal rule (the output) |
|---|---|---|
| Score (points / 10 / frame) | **0.404** (736 points) | **0.536** (976 points) |
| Frames answered | 182 | 123 (59 refused) |
| Wrong answers (> 8σ) | 26 (14.3%) | **0** |
| Within 1σ / 2σ / 4σ (of all frames) | 47.3 / 81.3 / 85.7% | 35.2 / 64.3 / 67.6% |
| Median error | 21.8 m | 20.3 m |
| Best possible score (refuse exactly the 26 wrong) | | 0.690 |

σ = √(8² + (3·max(h,100 m)/fx)²) m. Points: ≤1σ +10, ≤2σ +6, ≤4σ +3, ≤8σ 0, >8σ −20, refused 0.

The rule turns every wrong answer (−20 each, −520 points) into a refusal (0) and costs 31 right answers (+6 to +10 each) plus 2 in between.
Net **+240 points, 0.404 → 0.536**.

## 2. By flying height

| Height (frames) | ≤1σ | 1–2σ | 2–4σ | >8σ wrong | Within 2σ | Score (all) | Refused | Score (rule) |
|---|---|---|---|---|---|---|---|---|
| 800–1200 m (64) | 43.8 | 46.9 | 0.0 | 9.4 | 90.6 | 0.531 | 11 | 0.647 |
| 1200–1600 m (88) | 64.8 | 14.8 | 4.5 | 15.9 | 79.5 | 0.432 | 35 | 0.528 |
| 1600–2000 m (30) | 3.3 | 63.3 | 13.3 | 20.0 | 66.7 | 0.053 | 13 | 0.323 |
| **All (182)** | 47.3 | 34.1 | 4.4 | 14.3 | 81.3 | 0.404 | 59 | 0.536 |

(% of frames, no 4–8σ cases occur.) With the rule: 0 wrong in every band. Refusals rise with height (17% / 40% / 43%) because the
look-alike problem grows as the GSD coarsens. The rule gains +0.12 / +0.10 / +0.27 per band.

## 3. Accuracy of the answers

- Right answers (156 within 8σ): median 19.2 m, 90th percentile 42 m, 95th 46 m, worst 84 m; median 0.96σ.
- The 26 wrong frames are different places entirely, not near misses: errors 0.8–10.3 km, median 4.8 km. Little falls between 2σ and 8σ.
- Winner is the top-1 coarse candidate on 175 frames, rank 2 on 4, rank 3 on 2, rank 4 on 1.
- Re-check of the winner: 148 confirmed, 2 kept, 32 frames had no candidate passing the bar (answer taken as the best coarse candidate).

## 4. The refusal rule

Statistic `relgap = (coarse best − second best) / best` over the top-4 coarse candidates; refuse when ≤ 0.227.

| | Frames | relgap median | range |
|---|---|---|---|
| Wrong (26) | all refused | 0.041 | 0.006 – 0.195 |
| Right (≤2σ) refused (31) | refused | 0.144 | 0.031 – 0.219 |
| Right answered (117 within 2σ, 6 at 2–4σ) | answered | 0.365 (all right frames) | > 0.227 |

- AUC right vs wrong on this run: **0.964**. Youden's J = 0.831 at relgap 0.195 (all 26 wrong refused, 17% of right frames refused, score 0.567).
- The shipped threshold, **0.227**, comes from the rule study, which fitted its thresholds on these same Rajasthan 182 frames; it is therefore
  in-sample here (refuses 26/26 wrong and 31 right frames of 148, 21%). Unseen-site results (Changsha, Netherlands): `rejection_rule_report.md`.
  Youden's point on this run (0.195) would score 0.567 (+0.031), also in-sample.
- Share of right answers among those answered: 81.3% before the rule, **95.1%** after (the other 4.9% are 2–4σ, none wrong).

## 5. Speed

| | Mean | Median | Max |
|---|---|---|---|
| Time per frame | 7.0 s | 6.5 s | 14.7 s |

Total 21.3 min for 182 frames. Per frame on average: map crop 1.5 s, features 0.3 s, coarse search 3.7 s, fine checks 3.3 s (4 candidates).
Slow frames are the highest altitudes (1972 m took 14.7 s).

## 6. Reproducibility

This run reproduces the earlier saved sobel5 + top-4 run exactly: all 182 answers identical (max difference 0.0000 m), so the 0.404 / 0.536
figures are the same as in `sobel5_top4_package_report.md` and the README.

## 7. Comparison with the original CFOG (base, 16 candidates)

| | Base, all | **This**, all | Base + same rule | **This + rule** |
|---|---|---|---|---|
| Score | 0.361 | **0.404** | 0.551 | 0.536 |
| Wrong | 29 | 26 | 1 | **0** |
| Refused | 0 | 0 | 53 | 59 |
| Time / frame | 10.1 s | **7.0–7.3 s** | 10.1 s | **7.0 s** |

Honest reading: the gain from the pipeline changes is small and not statistically significant (+0.043 answer-all, p ≈ 0.25–0.33 in the package
report). With the rule applied, the base pipeline's score (0.551) is within noise of this one (0.536, difference −0.015); the base
rule threshold was fitted on these same frames. What this configuration clearly buys is **~30% less time per frame** at equal accuracy,
and **no wrong answers on this set**. Rule results come from this set and should be confirmed on unseen sites.

## 8. Limits

- The 26 wrong frames are not fixed, only refused: the true place was in the top 4 on most but not all of them (top-4 coverage 88.5% in
  `top4_cfog_report.md`), and on plain desert the scores do not separate look-alikes. A third of frames (59) give no answer.
- 1600–2000 m is weak: 20% wrong and 43% refused, so only 0.323 under the rule.
- Coarse-rank selection and the refusal threshold were developed on these same Rajasthan frames; this run is a replication, not an independent test.

## 9. Lower heights: 500–800 m (108 frames)

Run folder: `runs/rajasthan_108_500_800_this_folder/` (`pred.csv`, `run.log`, `evaluation/`); frame list `test_sets/rajasthan_108_frames_500_800m.csv`.
Same configuration, code, maps, DEM and flags as the 182 run, run on 26 Nov 2026. The frames are the 108 of the 500 Rajasthan frames at 509–796 m, with
the **same random 1–5 km start points** as the 182 set (taken from `offsets/meta_off1000_5000.csv`, offset median 2.9 km, max 4.9 km). Search ±5 km.
σ here is 11.0–14.3 m (the GSD term is small at this height).

| | Answer every frame | With the refusal rule |
|---|---|---|
| Score | **0.753** (813 points) | **0.753** (identical: the rule never fired) |
| Within 1σ / 2σ / 4σ | 63.0 / 95.4 / 96.3% | same |
| Wrong (> 8σ) | 4 (3.7%) | 4 (none refused) |
| Frames refused | 0 | 0 |
| Best possible score (refuse exactly the 4 wrong) | | 0.827 |

| Height (frames) | ≤1σ | ≤2σ | ≤4σ | Wrong | Score |
|---|---|---|---|---|---|
| 500–650 m (33) | 66.7 | 97.0 | 97.0 | 1 | 0.788 |
| 650–800 m (75) | 61.3 | 94.7 | 96.0 | 3 | 0.737 |
| **All (108)** | 63.0 | 95.4 | 96.3 | 4 | **0.753** |

- **Accuracy of right answers (104 frames):** median 10.3 m, 90th percentile 18 m, worst 29 m (median 0.81σ). Closer to the ground than the 800–2000 m run (median 19 m).
- **Wrong frames (4):** at 510 m (2.9 km off), 689 m (6.5 km), 756 m (0.8 km, a neighbouring place) and 770 m (6.7 km). 13 frames had no candidate passing the score bar and took the best coarse candidate.
- **The refusal rule does not help here.** Every frame has relgap ≥ 0.281 (right frames median 0.557); the 4 wrong frames have relgap 0.49–0.66, i.e. a confident wrong
  answer. AUC right vs wrong is 0.36 (worse than chance), so no threshold on this statistic separates them; the 0.227 threshold refuses nothing. The rule is a high-altitude tool: it gains +0.13 at 800–2000 m
  and is neutral at 500–800 m, but it also does no harm. Catching these 4 would need another statistic (4 frames is too few to design one).
- **Speed:** median 6.7 s, mean 8.1 s per frame (the mean includes a 40 s first frame with start-up); 14.5 min for 108 frames.
  Per frame: map crop 0.3 s, features 0.7 s, coarse search 4.9 s, fine checks 3.1 s. The coarse search is slower than at 800–2000 m because the 5–10 m cell grid is finer at low height.
- 108 frames is a small set; one frame is 0.9 points of accuracy. This run was not compared with base CFOG, so it shows the level of this configuration, not a gain over it.

## 10. Both runs together (290 frames, 500–2000 m)

| | Answer every frame | With the refusal rule |
|---|---|---|
| Score | 0.534 (1549 points) | **0.617** (1789 points) |
| Wrong answered | 30 | **4** |
| Refused | 0 | 59 (all in the 800–2000 m run) |
| Total time | 35.9 min (7.4 s per frame) | same |

The score falls with height: 0.753 at 500–800 m, 0.647 / 0.528 / 0.323 at 800–1200 / 1200–1600 / 1600–2000 m (rule applied).

## 11. Altitude table in 250 m bands (all three runs, 468 frames, rule applied)

Accuracy = points / 10 / frames (refused frames count 0). Answered = share not refused. Wrong = answered with error > 8σ (−20).
+10 / +6 / +3 = answered within 1σ / 2σ / 4σ (no answered frame landed in 4–8σ). The last two columns give the score if every frame were answered (rule off).
Data: 178 frames at 100–500 m (`rajasthan_178_100_500_this_folder`) + 108 at 500–800 m + 182 at 800–2000 m, all with 1–5 km start points, ±5 km search, same configuration.
(The 500 Rajasthan frames also include 32 above 2000 m, which were not run.) A frame is placed in a band by its flying height.

| Altitude band | n frames | Accuracy | Answered | Wrong | +10 | +6 | +3 | Refused | Accuracy, no rule | Wrong, no rule |
|---|---|---|---|---|---|---|---|---|---|---|
| 100–250 m | 70 | +0.179 | 38.6% | 3 | 11 | 12 | 1 | 43 | −0.391 | 29 |
| 250–500 m | 108 | +0.503 | 79.6% | 7 | 56 | 18 | 5 | 22 | +0.382 | 18 |
| 500–750 m | 80 | +0.781 | 100.0% | 2 | 50 | 27 | 1 | 0 | +0.781 | 2 |
| 750–1000 m | 51 | +0.671 | 96.1% | 2 | 25 | 22 | 0 | 2 | +0.651 | 3 |
| 1000–1250 m | 50 | +0.678 | 82.0% | 0 | 24 | 16 | 1 | 9 | +0.550 | 5 |
| 1250–1500 m | 54 | +0.533 | 61.1% | 0 | 24 | 7 | 2 | 21 | +0.624 | 5 |
| 1500–1750 m | 28 | +0.404 | 50.0% | 0 | 8 | 5 | 1 | 14 | −0.075 | 9 |
| 1750–2000 m | 27 | +0.304 | 51.9% | 0 | 1 | 11 | 2 | 13 | +0.004 | 6 |
| **Below 500 m (cumulative)** | 178 | +0.375 | 63.5% | 10 | 67 | 30 | 6 | 65 | +0.078 | 47 |
| **500–2000 m (cumulative)** | 290 | +0.617 | 79.7% | 4 | 132 | 88 | 7 | 59 | +0.534 | 30 |
| **All 468** | 468 | **+0.525** | 73.5% | 14 | 199 | 118 | 13 | 124 | +0.361 | 77 |

- Accuracy is **not** monotonic in height: it peaks at 500–1000 m (0.78 / 0.67) and falls both ways. Very low flights (100–250 m) are the worst band: 29 of 70 frames are wrong
  when every frame is answered (score −0.39), presumably because a low photo shows little ground and the desert is full of look-alikes (not tested here).
- The rule helps most where wrong answers are common: 100–250 m (−0.391 → +0.179), 250–500 m (+0.382 → +0.503) and 1500–1750 m (−0.075 → +0.404).
  It is a net loss at 1250–1500 m (0.624 → 0.533; 5 wrong refused, 16 right refused) and neutral from 500 to 1000 m.
- Below 500 m the rule leaves 10 wrong answers submitted (3 + 7), because they have high relgap (0.25–0.55); between 500 and 1000 m 4 remain; above 1000 m none.
- Bands hold 27–108 frames, so one frame moves a row noticeably.

## 12. Low heights: 100–500 m (178 frames)

Run folder `runs/rajasthan_178_100_500_this_folder/` (`pred.csv`, `run.log`, `evaluation/`); frames `test_sets/rajasthan_178_frames_100_500m.csv`. Frames at 101–469 m, start offset median 3.2 km. Same code, maps, DEM and flags.

| | Answer every frame | With the refusal rule |
|---|---|---|
| Score | **0.078** (wrong 47 = 26.4%) | **0.375** |
| Within 1σ / 2σ / 4σ | 44.9 / 68.5 / 73.6% | |
| Answered / refused | 178 / 0 | 113 / 65 (37 wrong, 25 right, 3 between) |
| Wrong answers submitted | 47 | 10 |
| Best possible score | | 0.606 |

- The refusal statistic still works here (AUC 0.854, against 0.96 at 800–2000 m): wrong frames have lower relgap. It catches 37 of 47 wrong answers and costs 28 right frames.
- Youden's point on this run is relgap 0.121 (score 0.438, in-sample): at this height a lower threshold would suit better than 0.227, but that threshold was not applied here.
- Speed: median 11.4 s per frame (slower than the 6.5–6.7 s at higher altitudes; the coarse search runs on a finer grid and the first frame took 20 s).
- This run was not compared with base CFOG.

## 13. Frames where the rule decides wrongly

`relgap_confusion_frames.zip` (in the main folder) lists the images over all 468 frames:
**A. confident wrong, submitted: 14 frames** (relgap above 0.227 but the answer is a different place; 10 at 100–500 m, 4 at 500–800 m, none above 800 m).
**B. right but refused: 61 frames** (28 at 100–500 m, 33 at 800–2000 m, none at 500–800 m; the answer would have scored +10 for 35, +6 for 21 and +3 for 5, i.e. 491 points lost).
Each group has a CSV (relgap, coarse scores, error, truth, answer, start point, height) and the image copies.
