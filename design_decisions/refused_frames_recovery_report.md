# Refused frames: what the 0.227 rule throws away, and what a matcher could win back

Pipeline: sobel5 CFOG, top-4 precise check, refusal rule `relgap <= 0.227` (this folder).
Data: Rajasthan 182 frames (800-2000 m, start 1-5 km off), `runs/rajasthan_182_this_folder/`
(`pred.csv`, `evaluation/per_frame.csv`). Score = points / (10 x frames); error <= 1 sigma +10, <= 2 sigma +6,
<= 4 sigma +3, <= 8 sigma 0, > 8 sigma -20 ("wrong"), refused 0; sigma = sqrt(8^2 + (3 x max(alt,100)/fx)^2) m.

Current score: **0.536** with the rule (976 points), 0.404 answering every frame.
"Would-be answer" below = the position the pipeline had before the rule refused it (`lat_answer`, `lon_answer`).

## 1. Refused frames by sigma band and height

Where the would-be answer of each refused frame lands:

| Height (frames) | <= 1 sigma (+10) | 1-2 sigma (+6) | 2-4 sigma (+3) | 4-8 sigma (0) | > 8 sigma wrong (-20) | Refused |
|---|---|---|---|---|---|---|
| 800-1200 m (64) | 4 | 1 | 0 | 0 | 6 | 11 |
| 1200-1600 m (88) | **18** | 2 | 1 | 0 | 14 | 35 |
| 1600-2000 m (30) | 0 | **6** | 1 | 0 | 6 | 13 |
| **All (182)** | **22** | **9** | **2** | **0** | **26** | **59** |

All 182 frames split by sigma band and whether the rule refused them:

| Error band | Answered | Refused | Total |
|---|---|---|---|
| <= 1 sigma | 64 | 22 | 86 |
| 1-2 sigma | 53 | 9 | 62 |
| 2-4 sigma | 6 | 2 | 8 |
| 4-8 sigma | 0 | 0 | 0 |
| > 8 sigma (wrong) | 0 | 26 | 26 |

The rule leaves no wrong answer in the answered set, but 33 of the 59 refused frames (56%) were right (within 4 sigma).

## 2. Points to gain if the matcher answers the refused frames

Scenario A, "recover the right ones": the new matcher answers the 33 right refused frames at the band they already
have, and the 26 wrong ones stay refused (0 points).

| Height | Score now | + recovered | New score | Gain |
|---|---|---|---|---|
| 800-1200 m | 0.647 (414 pts) | +46 | 0.719 | +0.072 |
| 1200-1600 m | 0.528 (465 pts) | +195 | **0.750** | **+0.222** |
| 1600-2000 m | 0.323 (97 pts) | +39 | 0.453 | +0.130 |
| **All** | **0.536 (976 pts)** | **+280** | **0.690** | **+0.154** |

The 280 points: 22 x 10 + 9 x 6 + 2 x 3.

Other reference points (all 182 frames):

| Case | Score |
|---|---|
| Current model with the rule | 0.536 |
| Scenario A (right refused frames recovered, wrong ones still refused) | 0.690 |
| Refused frames answered with our current answers (= answer every frame) | 0.404 (the 26 wrong cost -520) |
| Ceiling: all 59 refused frames answered within 1 sigma | 0.860 |
| Best possible from the existing answers (`score_best_possible`) | 0.690 |

Break-even for the matcher, applied to all 59 refused frames: one wrong answer (-20) cancels two answers within
1 sigma (+10 each). More than about two thirds of its answers must land within 1 sigma, or about 77% if they reach
only the 1-2 sigma band, before it adds anything over refusing them.

## 3. 1 sigma frames vs 1-2 sigma frames (right answers)

Medians over the 86 frames within 1 sigma and the 62 frames at 1-2 sigma:

| | <= 1 sigma | 1-2 sigma |
|---|---|---|
| Error (m) | 13.9 | 28.4 |
| Error (photo pixels) | 2.2 (mean) | 4.7 (mean) |
| Error (sigma) | 0.74 | 1.43 |
| Altitude (m) | 1319 | 1245 |
| s1 (best coarse score) | 0.169 | 0.153 |
| relgap | 0.375 | 0.344 |
| absgap | 0.063 | 0.054 |
| Fine score | 0.162 | 0.144 |
| Crop spread (m) | 12.5 | 13.8 |
| Re-check score | 0.163 | 0.165 |
| Re-check distance (m) | 1.5 | 2.1 |

- Our scores do not separate the two bands: AUC of each statistic for "<= 1 sigma vs 1-2 sigma" is 0.49-0.62
  (s1 0.54, s2 0.62, relgap 0.49, absgap 0.51, fine score 0.55, crop 0.45, re-check score 0.50). Both groups are
  the right place; they differ in how precisely it is pinned. Within 800-1200 m alone, s2 (AUC 0.78) and s1 (0.65)
  separate better, still weakly.
- The 1 sigma limit is about 3.2 photo pixels at every height (3.37 at 800-1200 m, 3.22 at 1200-1600 m, 3.12 at
  1600-2000 m). Frames within 1 sigma are off by about 2 px, frames at 1-2 sigma by about 4-5 px.
- Height decides the band: among right answers, 95% are 1-2 sigma at 1600-2000 m, 52% at 800-1200 m, 19% at
  1200-1600 m.
- There is no single map shift. The mean error vector of the right answers is (2.9 m N, 2.5 m E), std (14.3, 18.1);
  removing the median shift lowers the share within 1 sigma from 58% to 54%. The 1-2 sigma frames at 800-1200 m do
  lean 14-20 m east (mean 14.4, median 19.9 m).
- Refused frames: the refused 1-2 sigma frames are mostly the highest ones (median altitude 1859 m) with relgap 0.179;
  the refused <= 1 sigma frames have relgap 0.110, deeper in the refusal zone (median 13 m error, 0.60 sigma).
- Sharper placement is worth about as much as the matcher: moving the 53 answered 1-2 sigma frames to within 1 sigma
  would add 212 points (+0.116).

## 4. Caveats

- Everything is on Rajasthan 182, the set on which 0.227 was fitted (see `rejection_rule_report.md`); only these
  frames have a sobel5 + top-4 run.
- Refused frames are assumed to score 0, as in the earlier reports (not confirmed against the competition rules).
- Scenario A assumes the matcher keeps the same positions and refuses the same wrong frames; a real matcher will
  have its own errors, so read 0.690 as an upper bound for recovering the current right answers and 0.860 as the
  ceiling.
- Numbers are recomputed from `evaluation/per_frame.csv` and `pred.csv`; the 0.536 and 0.404 match
  `evaluation/summary.csv` and the README.
