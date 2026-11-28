<!-- Copied into ideaforge_sobel5_top4_youdenStat on 25 Nov 2026 as a record. File paths inside refer to the original repo (ideaforge_pipeline) unless they point into runs/. -->

# Report: how much the rejection rule improves the score, shown as frame frequencies (25 Nov 2026)

Question: if the pipeline refuses the frames whose best coarse CFOG candidate barely beats the runner-up, does the competition score
improve, and is the improvement visible in the same kind of frequency table (right / wrong × refused / answered) we used earlier?
Answer: yes, on all three datasets, including two the threshold was never fitted on. Background and the steps that led here:
`docs/rejection_rule_record.md`, `docs/top4_cfog_report.md`.

## 1. Summary

| | Rajasthan 182 (threshold fitted here) | Changsha 360 (unseen) | Netherlands 874 (unseen) |
|---|---|---|---|
| Wrong answers (> 8σ, −20 points), answer everything | 29 (15.9%) | 62 (17.2%) | 73 (8.4%) |
| Wrong answers that still get through with the rule | **1** | **0** | **0** |
| Frames refused (0 points) | 53 (29%) | 99 (28%) | 95 (11%) |
| of which wrong | 28 | 62 | 73 |
| of which right (≤ 2σ) | 24 | 22 | 20 |
| Share of answered frames that are right, before → after | 80.2% → 94.6% | 75.3% → 95.4% | 91.0% → 99.5% |
| Total points before → after | 657 → 1002 | 1428 → 2435 | 6440 → 7714 |
| **Score** (points / 10 / frame), before → after | **0.361 → 0.551** | **0.397 → 0.676** | **0.737 → 0.883** |
| Best possible (refuse exactly the wrong frames) | 0.680 | 0.741 | 0.904 |
| Gain, 95% interval (clusters resampled) | +0.190 (+0.071 … +0.320) | +0.280 (+0.059 … +0.606) | +0.146 (+0.074 … +0.223) |

Rule used: refuse a frame if relative gap (s1 − s2) / s1 ≤ **0.227**, where s1 and s2 are the best and second-best coarse CFOG scores.
The threshold was fitted on Rajasthan 182 only (at least 80% of wrong frames caught, maximum points) and applied unchanged to the others.
Score = points / (10 × frames); error ≤ 1σ +10, ≤ 2σ +6, ≤ 4σ +3, ≤ 8σ 0, more than 8σ −20, no answer 0.

## 2. The 2×2 frequency matrices

Right one wins = final error ≤ 2σ; right one loses = error > 8σ. Orange outline = the two cost cells (right answers refused, wrong
answers that still get through).

![2x2 frequency matrices](../runs/rejection_rule/matrix_2x2_frequencies.png)

| | Rajasthan 182 | | Changsha 360 | | Netherlands 874 | |
|---|---|---|---|---|---|---|
| | refused | answered | refused | answered | refused | answered |
| Right one wins | 24 | 122 | 22 | 249 | 20 | 775 |
| Right one loses | **28** | **1** | **62** | **0** | **73** | **0** |
| In between (2–8σ), not in the matrix | 1 | 6 | 15 | 12 | 2 | 4 |

Before the rule every wrong frame was answered (29, 62, 73 in the "answered" column for the second row). With the rule that cell is 1, 0, 0:
the rule moves 97%, 100% and 100% of the wrong frames into "refused". The price is the top-left cell: 16%, 8% and 3% of the right frames.

## 3. Frequencies before and after, per outcome

Frames per outcome band. "Before" = answer everything; "after" = refuse relative gap ≤ 0.227 (refused frames score 0).

![Before and after frequencies](../runs/rejection_rule/before_after_frequencies.png)

| Outcome | Rajasthan before | after | Changsha before | after | Netherlands before | after |
|---|---|---|---|---|---|---|
| ≤ 1σ (+10) | 85 | 68 | 244 | 227 | 778 | 763 |
| 1–2σ (+6) | 61 | 54 | 27 | 22 | 17 | 12 |
| 2–4σ (+3) | 7 | 6 | 22 | 11 | 6 | 4 |
| 4–8σ (0) | 0 | 0 | 5 | 1 | 0 | 0 |
| **> 8σ wrong (−20)** | **29** | **1** | **62** | **0** | **73** | **0** |
| refused (0) | 0 | 53 | 0 | 99 | 0 | 95 |
| Total | 182 | 182 | 360 | 360 | 874 | 874 |

The good bands lose a few frames (right answers that were refused) but the wrong band empties. Points accounting:

| | Points won (−20 frames removed) | Points lost (refused frames that would have scored) | Net | Frames refused |
|---|---|---|---|---|
| Rajasthan 182 | +560 | −215 | **+345** | 53 |
| Changsha 360 | +1240 | −233 | **+1007** | 99 |
| Netherlands 874 | +1460 | −186 | **+1274** | 95 |

Each wrong frame refused is worth +20; each right frame refused costs 3 to 10 (about 8 on average on Rajasthan). The rule pays off while it
refuses fewer than about 2.4 right frames per wrong frame: the actual ratios are 0.9, 0.4 and 0.3.

## 4. Why it works

The wrong frames have a small gap because there is no clear winner among the candidates: either a look-alike scores about as well as the
true place (Rajasthan, mostly), or the scene is featureless and nothing stands out (Netherlands: open water, tidal flats; 63–65 of 73 wrong
frames have no candidate on the true place at all). The relative gap of wrong frames is at most 0.187 (Netherlands, median 0.044);
right frames have a median of 0.64. AUC of the gap for right vs wrong: Rajasthan 0.943, Changsha 0.985, Netherlands 0.997.

## 5. Other rules and the choice of threshold

Score on each dataset:

| Rule | Rajasthan | Changsha | Netherlands |
|---|---|---|---|
| Answer everything | 0.361 | 0.397 | 0.737 |
| Refuse if s1 − s4 < 0.1 (old spread rule) | 0.236 | 0.698 | 0.879 |
| Refuse if gap s1 − s2 ≤ 0.023 | 0.553 | 0.647 | 0.872 |
| **Refuse if relative gap ≤ 0.227** | 0.551 | 0.676 | 0.883 |
| Best possible | 0.680 | 0.741 | 0.904 |

The old spread rule is the only one that loses points (on Rajasthan, where it refuses 130 of 182 frames): a fixed absolute threshold does not
carry across datasets whose score levels differ. The relative gap and the absolute gap do.

Threshold pooled over all three datasets (in-sample, one parameter): relative gap ≤ **0.135**.

| Dataset | 0.227 (Rajasthan fit) | 0.135 (pooled fit) | Own optimum (in-sample) |
|---|---|---|---|
| Rajasthan 182 | 0.551 | 0.552 | 0.557 |
| Changsha 360 | 0.676 | 0.709 | 0.709 |
| Netherlands 874 | 0.883 | 0.886 | 0.889 |

0.135 is at least as good as 0.227 everywhere and reaches each dataset's own optimum within 0.005. A lower threshold means fewer right frames refused.
It is a better default than 0.227 once more than one dataset is available, but fitted on the same data it is scored on, so confirm it on a
fourth dataset before adopting it.

## 6. Caveats

- **Refusal at 0 points is an assumption.** The scoring code treats "no answer" as 0, but we have not confirmed that the competition lets us
  decline a frame. If it does not, the rule cannot be used as it stands (a second check among the top 4 could stand in for refusal).
- Frames are not independent: Netherlands has 149 photos (5–8 frames each), Changsha comes in sequences, the other Rajasthan runs reuse the same
  photos. The intervals above resample whole photos / sequences; Changsha has few sequences, hence its wide interval.
- Rajasthan is the fit set, so its numbers are optimistic; Changsha and Netherlands are genuine out-of-sample checks of the 0.227 threshold.
- Different conditions across sets: Rajasthan real drone frames with the DEM; Changsha synthetic thermal views; Netherlands optical photo
  against an optical map of the opposite season, run without the DEM and without `--area-pool 2`.
- The Netherlands wrong frames are mostly coarse misses (the true place is not a candidate). That makes them the easy case for a refusal rule;
  the Rajasthan look-alike failures are the harder test and show a lower AUC (0.94).
- The share of frames refused (11–29%) is a real cost if the competition values answering every frame in some other way.

## 7. Reproduce

```
python scripts/eval/rejection_before_after.py          # figures and tables above; data in results/rejection_rule/data/
python scripts/eval/run_rejection_tests.py --datasets <json> --out <dir>      # the stand-alone test (also in rejection_rule_pack.zip)
```

Outputs: `results/rejection_rule/{before_after_frequencies.png, matrix_2x2_frequencies.png, summary.csv, tables.md}`.
