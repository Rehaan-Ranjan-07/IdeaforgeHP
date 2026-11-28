# Tile consensus as the refusal rule (27 Nov 2026)

Experiment only; the pipeline is unchanged. Code: `scripts/tile_consensus.py` (tile votes), `runs/tile_consensus/`
(`select_frames.py`, `run_all.sh`, `analyse.py`, per-anchor logs `*_tiles.csv`, per-frame features `*_features.csv`,
full tables `tables.md`).

## Idea

The coarse and fine CFOG scores are one number for the whole photo, so one dune ridge or road can carry a look-alike.
Here the flattened photo (same flattening, ground height and best turn as the pipeline's precise check) is cut into
3×3 overlapping tiles (45% of the frame side each). **Each tile is searched on its own over ±250 m** around the answer,
and its best match is a vote for where the drone is. **Consensus = share of tiles whose vote lands within 1.5σ (or 2σ)
of the answer.** At the true place most tiles agree; at a look-alike only the tiles holding the shared feature do.
This is spatial verification / Hough voting from keypoint matching (SIFT + RANSAC, image retrieval), applied to CFOG tiles.

**Rule tested: answer iff at least 4 of 9 tiles agree**, instead of relgap ≤ 0.227. The 4/9 bar is the round value of
the optimum on Rajasthan 182 (0.43); Rajasthan 108 is out-of-sample.

## Result: whole sets, same runs and answers, only the refusal rule changes

% of max score = points / (10 × frames). Wrong = > 8σ and answered.

| Dataset | Answer all | **relgap ≤ 0.227 (now)** | **Tile ≥ 4/9, tol 1.5σ** | Tile ≥ 4/9, tol 2σ | Tile 1.5σ + switch veto | Best possible |
|---|---|---|---|---|---|---|
| Rajasthan 182 (800–2000 m, fit set) | 40.4% (26 wrong) | 53.6% (0 wrong, 59 refused) | **67.7%** (0 wrong, 30 refused) | 68.7% (0 wrong, 27 ref.) | 67.1% (0 wrong, 31 ref.) | 69.0% |
| Rajasthan 108 (500–800 m) | 75.3% (4 wrong) | 75.3% (4 wrong, 0 refused) | **80.3%** (1 wrong, 4 refused) | 80.8% (1 wrong, 3 ref.) | 82.1% (0 wrong, 5 ref.) | 82.7% |

"Best possible" = refuse exactly the wrong frames, answer everything else with the current answers.
"Switch veto" = also refuse when the answer is > 250 m from coarse rank 1. Combining tile with relgap (refuse if either
says so) is worse than tile alone (52.6% / 80.3% / 51.9%), so tile consensus replaces relgap rather than adding to it.

## Why it works: what relgap refused, and what tile consensus does with it

Inside the relgap refused zone (tol 1.5σ, ≥ 4/9 agreeing):

| Dataset | Right frames released | Wrong frames released | AUC right vs wrong, relgap → tile |
|---|---|---|---|
| Rajasthan 182 | 30 / 31 | 0 / 26 | 0.83 → **1.00** |

And among the confident wrong answers relgap lets through, tile consensus refuses 3 of 4 on Rajasthan 108,
at a cost of 3 / 117 right answers refused.

Medians of consensus (share of agreeing tiles, 1.5σ): right answers 0.67–1.00, wrong answers 0.11–0.29, on every set.

## Limits

- The 4/9 bar and the 1.5σ tolerance were chosen on Rajasthan 182, so its row is in-sample. Rajasthan 108
  is not fitted, but there is one run per set and 108–182 frames each.
- Tolerance: 2σ is slightly better on both sets; 1.5σ was the pre-set choice. Thresholds above 5/9 refuse many
  right frames (sweep in `tables.md` s.4), so the rule is not flat around its optimum on the high side.
- Cost: this experiment re-runs the precise check for 5 places per frame (2.2–4 s per frame). In the pipeline only the
  winner needs the 9 tile searches, on top of the work already done: roughly 0.3–0.5 s per frame (not measured).
- Netherlands (optical) not run.
- Tile votes come from the same CFOG features. They break the whole-photo score into independent parts; they are not a
  second sensor or feature type, so a scene whose tiles are all look-alikes would still pass.

## Sigma tables and 2×2 matrices

Per height band, tile rule vs relgap vs answer-all: `runs/tile_consensus/sigma_tables.md` (script `sigma_tables.py`).
Rajasthan 500–2000 m (290): 72.4% vs 61.7%, wrong caught 29/30 vs 26/30, right refused 5/251 vs 31/251.
The relgap columns reproduce `rule_0227_500_2000m_report.md` exactly (61.7%).

Changsha rows were removed on 28 Nov 2026 together with the logs of that run; they will be added back from the new run.
