<!-- Copied into ideaforge_sobel5_top4_youdenStat on 25 Nov 2026 as a record. File paths inside refer to the original repo (ideaforge_pipeline) unless they point into runs/. -->

# Record: refusing doubtful answers from the coarse CFOG scores (25 Nov 2026)

Why this was done, what was found, how it was validated and how to repeat it. The stand-alone test package is
`rejection_rule_pack.zip` (code `run_rejection_tests.py`, reference data, README). Details of the earlier steps are in
`docs/top4_cfog_report.md`.

## 1. Problem

On the 182 Rajasthan frames (800–2000 m, random 1–5 km start, 5 km search, base settings) CFOG finds the true place among its top 4
coarse candidates in 161 frames (88.5%) and ranks it first in 155 (85.2%). Yet 29 frames (15.9%) end wrong (> 8σ): 9 are coarse misses,
20 are look-alikes that won although the true place was in the list. A wrong answer costs −20 points, no answer 0, a right answer +3 to
+10. So if doubtful frames can be recognised from the scores alone, refusing them gains points.

## 2. The measure

Coarse CFOG score = zero-mean normalised correlation of the photo's 9-channel edge-direction fingerprint against the map's,
slid over the whole search area (`ppt/matching/dense.py`, `ppt/search/area.py: coarse_peaks_gpu`). Candidates = its top peaks.
Candidate measures of doubt, from the top-4 scores s1 ≥ s2 ≥ s3 ≥ s4:

| Measure | AUC right vs wrong (Rajasthan 182) |
|---|---|
| s1 − s2 (gap) | **0.948** |
| s1 / mean(s2..s4) | 0.936 |
| s1 − s4 (spread) | 0.927 |
| s1 alone | 0.914 |
| (s1 − mean)² / Σ(s_i − mean)², share of the top-4 deviation | 0.892 |
| fine score of the answer | 0.888 |

(AUC = chance that a random right frame has a higher value than a random wrong one. "Right" = within 2σ, "wrong" = over 8σ. 146 right vs
29 wrong frames; bootstrap intervals overlap, so only "gap and ratio beat the dominance share" is solid.) The correlation matrix of the
four scores shows ranks 2–4 move together (r = 0.91–0.98): they are a shared background level, and rank 1 against that background is the
signal. The share-of-deviation measure saturates at 0.75 and ignores how large the lead is.

## 3. Points-aware threshold

Refusing a frame scores 0, so its gain is minus its own points. Net gain of a rule = 20 × wrong frames refused − points of right
frames refused. Points-aware Youden: J_pts = net gain / (20 × number of wrong frames); 1 = every wrong frame refused, nothing else lost.
Maximising it = maximising total points. A constraint "refuse at least 80% of the wrong frames" expresses the preference for fewer
right frames but not too many wrong ones.

Rajasthan 182 (answer-all 657 points, score 0.361; refusing exactly the wrong frames would give 0.680):

| Rule: refuse if | Flagged | Wrong caught | Score in-sample | Score, 5-fold CV |
|---|---|---|---|---|
| s1 − s4 < 0.1 (old) | 130 | 29 | 0.236 | — |
| gap ≤ 0.023–0.026 (≥ 80% caught) | 42–45 | 25–26 | 0.553 | 0.527 |
| gap, no recall constraint (≤ 0.011) | 24 | 20 | 0.559 | 0.517 |
| gap ≤ 0.05 (all wrong caught) | 89 | 29 | 0.420 | 0.435 |

Catching every wrong frame is not worth it: the last ones sit among many right frames. The old spread < 0.1 rule lost points (0.236).
Plain Youden's J (equal weights, true-positive rate − false-positive rate) picks gap ≈ 0.03 on this data, close to the points-aware choice.

## 4. Validation on other data

Thresholds fitted on Rajasthan 182 only, applied unchanged (score = points / 10 / frame):

| Dataset | Wrong | Answer all | AUC gap | gap ≤ 0.023 | rel gap ≤ 0.227 | Best possible |
|---|---|---|---|---|---|---|
| Rajasthan 182 (fit set) | 16% | 0.361 | 0.948 | 0.553 | 0.551 | 0.680 |
| Changsha 360 base | 17% | 0.397 | 0.988 | 0.647 | 0.676 | 0.741 |
| Changsha 360 sobel5 / grad1.5 | 17–18% | 0.390 / 0.372 | 0.989 / 0.988 | 0.655 / 0.663 | 0.669 / 0.647 | 0.740 / 0.733 |
| **Netherlands 874** (25 Nov, optical, no DEM, 149 photos) | 8.4% | 0.737 | 0.999 | 0.872 | 0.883 | 0.904 |

- Relative gap (s1 − s2) / s1 transfers better than the absolute gap: a threshold fitted on Changsha only (0.135) gives 0.552 on Rajasthan
  (own optimum 0.553); the absolute gap fitted on Changsha (0.052) gives only 0.399 because Changsha scores run higher. Use the relative gap.
- **Netherlands (874 frames, 1200–3000 m, 5 km disc start; logs returned 25 Nov):** the Rajasthan threshold, not refitted, lifts the score
  0.737 → 0.883 (relative gap ≤ 0.227): all 73 wrong frames refused, 20 of 795 right frames refused; gain +0.146 (95% +0.074 … +0.223,
  resampling the 149 photos). Wrong frames have a relative gap ≤ 0.187 (median 0.044), right frames median 0.64: the threshold sits in an empty
  valley. 63–65 of its 73 wrong frames are coarse misses (featureless water / tidal flats), so refusal is the only remedy there. The old
  s1 − s4 < 0.1 rule also works here (0.879) and on Changsha (0.698) but loses on Rajasthan (0.236); the gap and relative gap work on all three.
- Threshold pooled over the three datasets: relative gap ≤ 0.135 gives 0.552 / 0.709 / 0.886 (own optima 0.557 / 0.709 / 0.889). Better
  than 0.227, but in-sample: confirm on a fourth dataset. Full before/after frequency tables and charts: `docs/rejection_rule_report.md`.
- Bootstrap 95% interval of the score gain (frames treated as independent): Rajasthan +0.19 (+0.08 … +0.31); Changsha +0.25 (+0.18 … +0.33)
  absolute, +0.28 (+0.20 … +0.37) relative.
- The gain sits at the weak altitudes: Rajasthan 1800 m and above −0.34 → +0.31; Changsha 1400–1800 m +0.01 → +0.60; little changes where the
  pipeline is already right.
- A third Rajasthan run (214 frames, other starts, ±2.5 km search) has 61% wrong because the truth is mostly outside the search square;
  the gap catches 121 of 131 wrong frames (AUC 0.98). It shows refusal helps there but is not a clean test.

## 5. Caveats

- The Rajasthan fit set has only 29 wrong frames; in-sample numbers are optimistic, use the cross-validated ones.
- Changsha is synthetic high-altitude thermal views from one orthophoto, in sequences (frames are not independent) and it is the data the area
  rule was tuned on. The other Rajasthan runs reuse the same photos.
- **Refusal at 0 points is assumed.** The scoring code treats no answer as 0; whether the competition allows declining a frame has not been
  confirmed against the rules. The pipeline had its final rejection removed on 23 Nov 2026 (README), so this would be a new rule.
- Refusal is one policy. A flagged frame could instead get a second, independent check among the top 4 (rank 1 is right in 155 frames),
  which could win back some of the right frames the rule refuses; not tried.
- Netherlands is optical photo vs optical map of the opposite season, run without the DEM and `--area-pool 2`, frames from 149 photos (not independent).

## 6. Reproduce

In this repo: `scripts/eval/plot_top4_cfog.py`, `plot_spread_threshold.py`, `plot_top4_cov.py`, `measure_roc.py`, `points_threshold.py`,
`validate_rejection_rule.py` (results next to the run in `results/rajasthan/edge_variants/`). On any machine without the repo:
`rejection_rule_pack.zip` → `python run_rejection_tests.py`.
