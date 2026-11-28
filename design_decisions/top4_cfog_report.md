<!-- Copied into ideaforge_sobel5_top4_youdenStat on 25 Nov 2026 as a record. File paths inside refer to the original repo (ideaforge_pipeline) unless they point into runs/. -->

# Top-4 CFOG candidates: finding the place is solved, choosing between candidates is not

25 Nov 2026. Run: `results/rajasthan/edge_variants/far_r5k_800_2000_live` (variant `base`), 182 Rajasthan frames at 800–2000 m,
random 1–5 km start, far mode (±5 km search), candidates logged with `--area-log-cands`. Plot script:
`scripts/eval/plot_top4_cfog.py`.

## 1. Conclusion

- CFOG does its job as a **candidate finder**. The true place is among the top 4 coarse candidates in 161 of 182 frames (88.5%),
  and rank 1 in 155 (85.2%).
- The pipeline's **final choice among candidates is the weak step**. 29 frames end wrong (> 8σ): 9 are coarse misses (the place
  never became a candidate), **20 are look-alikes that won although the true place was in the list**.
- The scores do not separate the true place from look-alikes on plain desert. All 29 wrong frames have a top-4 score spread
  under 0.1, but so do 96 frames that came out right. A margin rule cannot tell them apart.
- The current fine re-ranking is **worse than the coarse ranking it starts from** (section 5).
- Proposal: keep CFOG as the candidate generator, keep only the top 4 (or top 8 if latency allows), and pick the winner among them
  with a second, independent cue.

## 2. How the coarse score is made

1. The photo is flattened to a north-up metric image from its own metadata row and the DEM, shrunk to the coarse grid
   (about 5–7 m per pixel here), with a few height bands tried for scale.
2. Every pixel gets a CFOG fingerprint: edge strength in 9 unsigned orientations (0–180°), so heat-vs-daylight contrast reversal
   still matches. The map has the same fingerprint (precomputed or pooled from 1 m).
3. The photo is slid over the whole ±5 km search area at 5 small turns (−3 … +3°). Score at each position
   = zero-mean normalised correlation summed over the 9 channels (−1 … 1). Positions with under 85% of the photo on the map get −1.
4. The top peaks, kept apart by non-maximum suppression (at most 16), are the candidates. Rank = score order.
5. Each candidate then gets a precise local check (fine score and position). The final answer is chosen by the **fine** score.

Code: `ppt/matching/dense.py` (`cfog`, `match_translation`), `ppt/search/area.py` (`coarse_peaks_gpu`, `coarse_search`).

## 3. Plots

Top 4 coarse scores per image, frames sorted by flying height. Orange ring = the candidate sitting on the true place (same
square-window rule as `far_variant_report.py`). Orange tick on the axis = the true place is not in the top 4.

![Top 4 coarse CFOG scores, all 182 frames](../runs/rajasthan_182_far_runs/far_r5k_800_2000_live/top4_cfog_scores_base.png)

Same, only the 130 frames where rank 1 minus rank 4 is below 0.1 (no clear winner):

![Top 4 coarse CFOG scores, spread under 0.1](../runs/rajasthan_182_far_runs/far_r5k_800_2000_live/top4_cfog_scores_base_within0.1.png)

What they show:

- At 800–1200 m rank 1 often stands out (0.2–0.4). Above 1600 m it is mostly 0.1–0.2, close to the others.
- Ranks 2–4 form a flat cloud at about 0.08–0.15 at every height, so they carry almost no information.
- Only 6 of the 161 frames with the true place in the top 4 have it at rank 2–4. 21 frames miss it, clustered above 1500 m.

| Height band | Frames | Median rank 1 / 2 / 3 / 4 | True place is rank 1 | True place in top 4 |
|---|---|---|---|---|
| 800–1200 m | 64 | 0.218 / 0.117 / 0.111 / 0.108 | 59 | 61 |
| 1200–1600 m | 88 | 0.144 / 0.105 / 0.098 / 0.093 | 78 | 80 |
| 1600–2000 m | 30 | 0.133 / 0.096 / 0.086 / 0.082 | 18 | 20 |
| All | 182 | 0.148 / 0.106 / 0.098 / 0.094 | 155 | 161 |

## 4. Margin against outcome

Margin = rank 1 minus rank 4 coarse score. Right = final answer within 2σ. Wrong = more than 8σ off. 7 frames at 2–8σ are not
shown (5 small margin, 2 large).

| | Margin < 0.1 | Margin ≥ 0.1 | Total |
|---|---|---|---|
| Right one wins | 96 | 50 | 146 |
| Right one loses | 29 | 0 | 29 |
| Total | 125 | 50 | 175 |

A large margin is safe (50 of 50 right). A small margin carries all the risk (29 of 125 wrong, 23%), but the 96 right and 29 wrong
look the same on this measure. Rank 1 minus rank 2 gives the same picture (98 / 29 below 0.1, 48 / 0 above).
"Reject if margin < 0.1" would throw away 96 correct answers to catch 29 wrong ones.

## 5. Why the final choice is the problem

Offline re-scoring of the logged candidates (`scripts/eval/rescore_candidates.py`, `rescore_tables.csv`; the winner's tilt
refinement is not replayed):

| Rule for the winner | Wrong (> 8σ) | Within 2σ | Score |
|---|---|---|---|
| Fine score (current, as logged) | 15.9% | 80.2% | 0.361 |
| Top coarse candidate | 11.0% | 83.5% | 0.485 |

Picking CFOG's own rank 1 beats the fine re-ranking, so the fine score is not discriminating either.

## 6. Proposal: pick the winner among the top 4–8

How many candidates a chooser needs to see (true place within the precise-check window of a candidate):

| Candidates kept | Frames with the true place | % |
|---|---|---|
| 1 | 155 | 85.2 |
| 2–4 | 161 | 88.5 |
| 6 | 163 | 89.6 |
| 8 | 165 | 90.7 |
| 12–16 | 166 | 91.2 |

- Top 4 gets almost everything. Top 8 adds 4 frames (2%). Nothing past 12 helps.
- The ceiling for a perfect chooser on the top 4 is 88.5% right, against 85.2% for rank 1 and about 84% for the current pipeline.
  The remaining 11.5% are coarse misses, which no chooser can fix.
- Latency (this laptop): the precise step costs about 4.8 s per frame for about 11 candidates, roughly 0.45 s each. Top 4 is
  about 1.8 s and top 8 about 3.6 s, against about 10 s per frame today. A chooser can afford about 0.5–1 s per candidate at k = 4.
  The cost per candidate on the Jetson is not measured and decides between k = 4 and 8.

## 7. Next steps (nothing below is tested yet)

1. Offline test on the logged top-4 candidates: compare winner rules (fine score, coarse × fine, candidate-vs-candidate check)
   by how many of the 161 reachable frames each gets right. No new model runs needed.
2. Prototype a second, independent cue on the top 4 only: DINOv2 or LoFTR matching, a DEM relief or height-consistency check, or the
   vignette fix (stage 3 approach 1) to sharpen CFOG itself.
3. Look at the 20 look-alike frames to see what the wrong candidates have in common.
4. Measure per-candidate time on the Jetson to fix k.
5. The 9 coarse misses and the 1600–2000 m band (rank 1 true in only 18 of 30) need a better candidate generator, not a chooser.
