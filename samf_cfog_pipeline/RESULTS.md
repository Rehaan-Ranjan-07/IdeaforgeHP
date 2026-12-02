# Results (Colab T4; starts moved up to 5 km from the truth, seed 0; new preprocessing)

`PS acc` = points / (10 x frames). Sigma bins count frames by error: <= 1 sigma (+10), <= 2 (+6), <= 4 (+3), <= 8 (0), > 8 (-20), no match (0). `Truth in places` = the true place is among the places sent to the check. CSVs: `results/`.

## 1. The current pipeline (`blocks_wide`) against the frozen 2026-11-28 run (same frames, same starts)
| | Dahisar frozen | Dahisar **now** | Pokaran frozen | Pokaran **now** |
|---|---|---|---|---|
| ps_accuracy | 0.825 | **0.768** | 0.765 | **0.696** |
| the frozen run without refinement (from its refinement table: -56 / -76 points) | 0.814 | | 0.722 | |
| wrong answers (-20) | 4 | 4 | 0 | 1 |
| no match | 74 | 95 | 16 | 18 |
| median / p90 seconds | 7.01 / 11.01 | 4.75 / 10.88 | 7.86 / 9.59 | 5.22 / 10.17 |
| checks per frame (mean) | 5.0 | 2.4 | 4.3 | 1.5 |
| truth in the listed places | 0.894 | 0.898 | 0.898 | 0.899 |

By height (now): Dahisar 0-150 m 0.704, 150-250 m 0.782, 250-350 m 0.905, 350-500 m 0.818. Pokaran 0-150 m 0.625, 150-250 m 0.450, 250-350 m 0.839, 350-500 m 0.731. Above 250 m the current pipeline equals the frozen run without refinement; the loss is below 250 m. About 61 % of the Pokaran gap is the removed refinement. **Changsha has not been run with this pipeline.**
Frozen = adaptive K, B's answer rules and early stop, pose refinement (section 4). Its code state is the 2026-11-28 package.

## 2. The block evidence (from `candidates.jsonl`; truth only used for grading)
| sig of checked places | median | 90th | 99th | max |
|---|---|---|---|---|
| Dahisar wrong places (786) | 0.0 | 1.79 | 2.23 | 4.81 |
| Dahisar right places (413) | 25.1 | 46.0 | 58.0 | 62.1 |
| Pokaran wrong places (111) | 0.0 | 0.0 | 2.74 | 2.85 |
| Pokaran right places (160) | 35.6 | 51.2 | 67.7 | 68.5 |
- Right answers have sig >= 19 on Pokaran and >= 3.9 on Dahisar; the best wrong place reaches 2.85 / 4.81. Threshold: 2.18.
- Null calibration (Dahisar wrong places): the share with sig >= 1 / 2 / 3 is 11.3 % / 3.9 % / 0.4 % against a nominal 10 % / 1 % / 0.1 %: the binomial null is close at 1 and about 4x too light in the 2-3 tail, a shift of about 0.6 in sig.
- The 5 wrong answers have sig 2.21, 2.23, 2.23, 4.53 (Dahisar) and 2.23 (Pokaran): four just above the threshold (partly a selection effect: the first place that passes ends the frame).
- 95 % of Pokaran answers (152 of 160) came after the first check, none wrong.
- A higher threshold (analysis only, not applied): 3.0 removes 3 of 4 wrong answers on Dahisar at the cost of putting 3 of 401 right answers on hold (worst case +0.006) and removes the one wrong answer on Pokaran at no cost; above about 4 it loses more than it gains. Any value chosen now was chosen after seeing both sites; Changsha is the clean check.

## 3. Why frames are refused (current pipeline)
- **Dahisar, 95:** 42 the truth is outside the 50 places; **43 the truth is in the list but never reached in 8.5 s** (ranks 6-42, after 4-10 checks); about 10 the right place was found but the blocks did not agree (low-contrast frames at 120-250 m); 1 the check landed elsewhere.
- **Pokaran, 18:** 11 truth not in the list; 3 in the list but not reached (ranks 11-16); 3 reached but the check landed elsewhere; 1 found with 0 of 11 blocks agreeing.
The time limit is the largest avoidable cause; the block test itself causes few.

## 4. The frozen 2026-11-28 runs (adaptive K, B's answer rules, pose refinement): D1 alone, Config A alone, D1 + Config A
**Dahisar, 500 frames**
| Height | | Frames | PS acc | Points | <= 1 sigma | <= 2 | <= 4 | <= 8 | > 8 | No match | Truth in search | Truth in places | Median s | p90 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-150 m | D1 | 287 | 0.551 | 1580 | 164 | 0 | 0 | 0 | 3 | 120 | 0.620 | 0.620 | 8.75 | 11.48 |
| | Config A | 287 | 0.713 | 2046 | 208 | 1 | 0 | 0 | 2 | 76 | 0.756 | 0.756 | 7.02 | 11.22 |
| | **D1 + Config A** | 287 | **0.753** | 2160 | 220 | 0 | 0 | 0 | 2 | 65 | 0.836 | 0.836 | 7.02 | 11.19 |
| 150-250 m | D1 | 56 | 0.721 | 404 | 40 | 4 | 0 | 0 | 1 | 11 | 0.625 | 0.786 | 7.35 | 11.11 |
| | Config A | 56 | 0.739 | 414 | 43 | 4 | 0 | 0 | 2 | 7 | 0.786 | 0.911 | 6.93 | 10.86 |
| | **D1 + Config A** | 56 | **0.757** | 424 | 44 | 4 | 0 | 0 | 2 | 6 | 0.911 | 0.929 | 7.12 | 10.64 |
| 250-350 m | D1 / Config A / **D1 + A** | 113 | 1.000 | 1130 | 113 | 0 | 0 | 0 | 0 | 0 | 0.814 / 0.885 / 0.912 | 0.991 / 1.000 / 1.000 | 6.40 / 6.39 / 6.52 | 7.84 / 7.74 / 7.86 |
| 350-500 m | D1 | 44 | 0.864 | 380 | 38 | 0 | 0 | 0 | 0 | 6 | 0.977 | 0.932 | 7.45 | 11.62 |
| | Config A | 44 | 0.932 | 410 | 41 | 0 | 0 | 0 | 0 | 3 | 0.909 | 0.955 | 7.55 | 8.62 |
| | **D1 + Config A** | 44 | **0.932** | 410 | 41 | 0 | 0 | 0 | 0 | 3 | 1.000 | 0.955 | 7.77 | 10.77 |
| **All** | D1 | 500 | 0.699 | 3494 | 355 | 4 | 0 | 0 | 4 | 137 | 0.696 | 0.750 | 7.24 | 11.34 |
| | Config A | 500 | 0.800 | 4000 | 405 | 5 | 0 | 0 | 4 | 86 | 0.802 | 0.846 | 6.80 | 11.02 |
| | **D1 + Config A** | 500 | **0.825** | 4124 | 418 | 4 | 0 | 0 | 4 | 74 | 0.876 | 0.894 | 7.01 | 11.01 |

**Pokaran, 178 frames below 500 m (D1 vs D1 + Config A)**
| Height | | Frames | PS acc | Points | <= 1 sigma | <= 2 | <= 4 | > 8 | No match | Truth in search | Truth in places | Median s | p90 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-150 m | D1 | 40 | 0.517 | 207 | 12 | 13 | 3 | 0 | 12 | 0.600 | 0.600 | 8.10 | 11.92 |
| | **D1 + Config A** | 40 | **0.665** | 266 | 17 | 15 | 2 | 0 | 6 | 0.825 | 0.825 | 7.69 | 10.50 |
| 150-250 m | D1 | 30 | 0.570 | 171 | 12 | 5 | 7 | 0 | 6 | 0.833 | 0.867 | 7.97 | 11.06 |
| | **D1 + Config A** | 30 | **0.580** | 174 | 12 | 5 | 8 | 0 | 5 | 0.900 | 0.900 | 8.19 | 11.39 |
| 250-350 m | D1 | 59 | 0.744 | 439 | 37 | 10 | 3 | 0 | 9 | 0.746 | 0.847 | 7.65 | 10.26 |
| | **D1 + Config A** | 59 | **0.846** | 499 | 43 | 10 | 3 | 0 | 3 | 0.898 | 0.915 | 7.79 | 8.98 |
| 350-500 m | D1 | 49 | 0.863 | 423 | 36 | 10 | 1 | 0 | 2 | 0.878 | 0.918 | 7.63 | 9.05 |
| | **D1 + Config A** | 49 | **0.863** | 423 | 36 | 10 | 1 | 0 | 2 | 0.958 | 0.938 | 7.93 | 8.95 |
| **All** | D1 | 178 | 0.697 | 1240 | 97 | 38 | 14 | 0 | 29 | 0.764 | 0.815 | 7.75 | 10.89 |
| | **D1 + Config A** | 178 | **0.765** | 1362 | 108 | 40 | 14 | 0 | 16 | 0.898 | 0.898 | 7.86 | 9.59 |

**Changsha, 500 frames (third area, different camera, shrunk to 320 x 256, 60 s check budget; frozen pipeline, D1 + Config A):** ps 0.816, 412 within 1 sigma, 3 within 2 sigma, **3 wrong** (kilometres off), 82 no match; truth in search 0.992; median error of answered frames 3.2 m; median 3.0 s, p90 18.6 s per frame. By flight: village day 0.920, village night 0.944, city day 0.672, city night 0.726 (city = repetitive built-up scenes: the old answer rules rejected 32 correct and 46 wrong estimates). Independence of D1 / Config A from this dataset is unconfirmed.

## 5. Variants tried on the way (Dahisar, same frames)
| variant | idea | ps / wrong / median s | outcome |
|---|---|---|---|
| `derived` | stop when the best place is a Student-t outlier among checked places and the 4-part crop test agrees | 0.715 / 4 / 9.43 | 129 refusals; dropped |
| `blocks` | block-binomial, each block searched +-1 block side | 0.740 / 13 / 4.42 | wrong places reached sig 3.5; replaced |
| **`blocks_wide`** | blocks searched over the whole check window | **0.768 / 4 / 4.75** | **current** |
| `blocks_wide_pool2` | pool 150 before the ordering, 50 kept | 0.790 / 6 / 4.71 (Pokaran 0.675 / 4) | truth-in-list up but more wrong answers; not adopted |

## 6. Retrieval-only tests (the search stage, not the answer stage)
Config A alone put the true place in the search list far more often than D1 (Dahisar adaptive hit 0.806 vs 0.672); D1 + Config A (averaged) 0.846; SAMF-Swin added nothing and is not used.
- **Spectrum of the map tiles:** smooth power-law decay, no elbow, curves of a model close across sites. Variance explained at 256 / 512 / 1024 / 2048 directions: D1 89-93 / 94.5-96.6 / 98.2-98.8 / 99.6-99.8 %; Config A 95-97 / 98-98.5 / 99.4-99.5 / 99.97 %. 99 % of the variance needs about 1,100-1,400 directions (D1) and 690-820 (Config A).
- **Whitening dimension** (mean over Changsha / Dahisar / Pokaran, truth in the list): D1 top-8 .601 / .590 / .598 / **.643** at 256 / 512 / 1024 / 2048; Config A .664 / .708 / **.710** / .707; D1 + Config A .776 / .783 / .798 / **.823** (top-50 .891 / .906 / .913 / **.929**). D1 and the fusion gain 2-6 points at 2048 on Dahisar and Pokaran; Config A is flat from 512 to 1024 on two sites. Differences under about 2 points are noise. The default stays 1024 until the per-model policy is settled.
- **Minimum distance between places** (`nms_frac`): 0.4 = 0.5 and 0.6 = 0.7 in recall; 0.6 removes the near-duplicates (about 1-2 of the first 8 places at 0.5) but loses truth hits on every model and site (fusion top-50 -2.4 to -6.9 points). 0.5 is kept.
