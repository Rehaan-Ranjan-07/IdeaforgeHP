# Why 30 Rajasthan frames are wrong, and why few answers land within 1σ (27 Nov 2026)

Data: Rajasthan 290 frames (500–2000 m) of this pipeline (`runs/rajasthan_108_500_800_this_folder/`,
`runs/rajasthan_182_this_folder/`), plus Changsha 240 for the chooser test. Ground truth used only for diagnosis.
Code and logs: `scripts/diagnose_truth.py`, `scripts/diagnose_refine.py`, `runs/diagnose_wrong/`.

## 1. The 30 wrong answers: what the true position scores

For every wrong frame the true position was scored with the pipeline's own checks: coarse score (±300 m coarse search
around the truth, same settings; the coarse cell is the photo's own pixel at these heights, so this is the score the 5 km
search sees there), precise score (same ±fine window and 17 turns), tile consensus. 21 right frames as a reference.

| Cause | Frames | Heights | What the numbers show |
|---|---|---|---|
| **A. Truth was in the top 4, the chooser picked a look-alike** | **13** | all 4 at 500–800 m, 9 at 900–1880 m | 500–800 m: the truth was coarse rank 1 with a strong precise score (0.17–0.33 vs 0.10–0.13 for the winner) but **failed the crop test** (crop spread 13–27 m vs limit ≈ 14 m), so a weaker candidate that passed won. 900–1880 m: truth and look-alike score the same (≈ 0.08–0.13). **In all 13, tile consensus at the truth (0.38–1.00) beats the answer's (0.11–0.60).** |
| B. Truth scores ≥ the 4th candidate but was not listed | 3 | 1520–1975 m | a search defect; most likely peak suppression (peaks must be ≥ max(150 m, footprint/3) apart, ≈ 950 m at 1900 m), so a slightly higher look-alike nearby removes the truth |
| C. Look-alikes outscore the truth already at the coarse step | 11 | 1057–1974 m | coarse at truth 0.06–0.10 vs 4th candidate 0.08–0.11; precise score at truth also lower than the answer's in 9 of 11. CFOG itself prefers the look-alike |
| D. No coarse peak at the truth | 3 | 1077–1815 m | precise score at truth 0.05–0.06: the photo barely matches the map there |

Medians, wrong vs right frames: coarse score at truth 0.098 vs 0.167, precise 0.083 vs 0.128. The wrong frames are
low-texture scenes where every candidate scores ≈ 0.1.

### Fix for A: choose the winner by tile consensus (simulated offline, not built)

Among the top-4 candidates pick the one whose tiles agree most (2σ), refuse if under 4/9. Tile votes of c0–c3 were already
logged by the tile experiment; a switched-to candidate is scored from its logged coarse position (right/wrong reliable,
the exact σ band approximate, so Rajasthan gains are likely understated).

| Data | Now (rank + crop chooser, tile refusal) | Tile chooser + tile refusal | Wrong → right | Wrong answered |
|---|---|---|---|---|
| Rajasthan 500–800 m (108) | 873 (80.8%) | 885 (81.9%) | 3 | 1 → 1 |
| Rajasthan 800–2000 m (182) | 1250 (68.7%) | 1274 (70.0%) | 10 | 0 → **3** |
| Changsha (240) | 1380 (57.5%) | **1595 (66.5%)** | 40 | 3 → **8** |

No right answer became wrong, but a few more wrong answers get through; it needs a guard (e.g. a margin between the
best and second-best candidate's consensus) before it goes in.

### Fix for B (and part of C): candidate recall

Smaller peak-suppression radius at high altitude and/or top 8 instead of top 4. With tile consensus doing the choosing,
extra look-alike candidates no longer hurt. Not tested yet.

### C and D

Need better matching features than CFOG on low-texture desert (the stage-3 ideas: vignette fix, learned features).

## 2. Why only 59% of the right answers land within 1σ

1σ is ≈ 3.2–3.8 photo pixels at every height (σ = √(8² + (3·GSD)²)). Right answers miss by a median 3.1 px.

**The error is a pointing (attitude) error, not random noise.** Written as a viewing-angle error in the drone's frame
(error / height), right answers before refinement sit **+0.5° to +1.1° ahead** of the truth and **−0.6° to +0.9° to the
side**, with a scatter of ≈ 0.6°. At 1400 m, 1° is ≈ 24 m ≈ 1σ.

| Height | n | within 1σ before refinement | after refinement (pipeline) | along / across bias after (deg) | across scatter (deg) |
|---|---|---|---|---|---|
| 500–800 m | 104 | 50% | 65% | +0.22 to +0.42 / −0.63 to +0.66 | 0.70–0.76 |
| 800–1200 m | 58 | 34% | 50% | +0.64 to +0.72 / +0.28 to +0.34 | 0.65–0.98 |
| 1200–1600 m | 74 | 59% | 77% | +0.22 to +0.32 / +0.37 to +0.47 | 0.54–0.61 |
| 1600–2000 m | 24 | 4% | **0%** | +0.62 / **+1.07** | **0.25** |
| All | 260 | 45% | 59% | | |

- **The tilt refinement works for along-track and not across-track.** It runs on 85% of frames (≥ 15 agreeing blocks,
  accepted on 221 of 260) and lifts within-1σ from 45% to 59%. Its correction follows the true error along the heading
  (correlation 0.72) but hardly across it (0.19). At 1600–2000 m the remaining error is a very steady **+1.07° to the
  right** (scatter 0.25°, every heading), which no frame there gets inside 1σ with.
- **It is not one constant.** One correction fitted on the other areas and applied to each held-out area (29 areas):
  59.2% → 60.8% within 1σ, +31 points. The bias differs between flights (across −0.6° at 500–650 m, +0.5° at 650–800 m,
  +1.1° at 1600–2000 m), so a fixed boresight offset cannot fix it.
- **Not the principal point.** The metadata has cx = 163.49, cy = 121.69 on 320 × 256 (3.5 / −6.3 px off-centre, ≈ 1.0° /
  1.8°), but that would give the same bias at every height and flight; it does not.
- **Not a GPS/photo time lag.** That would be a constant distance along the track; the along error grows with height
  (≈ 9 m at 575 m, ≈ 37 m at 1850 m), i.e. it is an angle.
- **Lead: roll.** The across error goes with the roll reading (correlation +0.37, ≈ 0.03° of error per degree of roll;
  roll readings vary by ±8.7°). A roll scale or axis error, or roll that the block fit cannot separate from a sideways
  shift, both fit.

### What would raise the 1σ share

1. Find out why the refinement does not correct across-track tilt (roll vs sideways position trade-off in
   `ppt/photo/refine.py`; prior 3°, soft-L1, ~21 blocks). Ceiling if it corrected across as well as along: most of the
   1600–2000 m band moves from 1–2σ to within 1σ (+4 points per frame).
2. Test a roll-reading correction (scale / sign / axis) against the across error, with areas held out.
3. Estimate the bias per flight from the confident frames of the same flight, if frames of a flight may be used together
   (competition rules to check).

## 3. Caveats

- Diagnosis uses the ground truth; nothing above is a validated pipeline change except the facts about what scored what.
- The tile chooser numbers are an offline simulation from logged candidate positions.
- 24–30 frames at 1600–2000 m come from few flights; the +1.07° bias may be one flight's.
