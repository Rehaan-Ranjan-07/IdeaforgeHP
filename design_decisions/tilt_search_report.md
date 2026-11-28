# Tilt search (roll / pitch / yaw brute force): FAILED, not adopted (27 Nov 2026)

## Idea

Try tilt offsets in each direction (roll and pitch within -3 to +3 deg, the range possibly wider if a frame stays under
8 s) on top of the metadata attitude. Keep the offset whose re-flattened photo gives the best CFOG match score. The goal
was to correct roll / pitch / yaw reading errors of up to ~3 deg and so pull right answers inside 1 sigma
(see `wrong_and_precision_report.md` s.2: the leftover error is a pointing error of ~0.5-1 deg).

## How it was tested

- Taken at the pipeline's logged answer of each frame (`runs/rajasthan_182_this_folder/pred.csv`,
  `runs/rajasthan_108_500_800_this_folder/pred.csv`).
- For every (rx, ry) offset on a grid of -4.5..4.5 deg in 0.5 deg steps (rx = about the image-right axis ~ pitch,
  ry = about the image-down axis ~ roll):
  - the photo was re-flattened with that offset added to the attitude;
  - it was matched over the same small map window with the same CFOG correlation and turn as the precise check;
  - the score and the resulting position were logged.
- Yaw was swept separately: turn of the precise check +-1.5 deg in 0.5 deg steps, at offset 0.
- Every range, step and search pattern was then replayed offline from the logged score surfaces.
- Data: 47 frames (500-2000 m) whose answer was already within 8 sigma. The search targets precision, not look-alikes.
- Ground truth was used only to measure errors.
- The runs were stopped after 50 frames because the result was clear. The code and logs were deleted afterwards; this
  report is what is kept.

## Results (47 frames)

| Method | Within 1 sigma | Within 2 sigma | Points | Tries (~ s per frame) |
|---|---|---|---|---|
| No tilt correction (precise check) | 47% | 89% | 355 | 0 |
| **Block-fit refinement (current pipeline)** | **62%** | **96%** | **392** | 0 |
| Grid +-1 deg, step 1 | 26% | 79% | 300 | 9 (0.5) |
| Grid +-1 deg, step 0.5 | 19% | 75% | 282 | 25 (1.3) |
| Grid +-2 deg, step 0.5 | 0% | 30% | 180 | 81 (4.3) |
| Grid +-3 deg, step 0.5 | 0% | 23% | 165 | 169 (8.9) |
| Grid +-3 deg, step 1.5 | 4% | 17% | 149 | 25 (1.3) |
| Grid +-4.5 deg, step 0.5 | 0% | 23% | 127 (1 wrong) | 361 (19) |
| Hill climb from 0, step 1 then 0.5 | 0% | 23% | 162 | ~28 (1.5) |
| Grid +-3, score - 0.01 x tilt^2 (pull toward the reading) | 38% | 85% | 333 | 169 (8.9) |
| Yaw +-1.5 deg, step 0.5 | 47% | 92% | 358 | 7 (0.4) |
| Best grid cell in hindsight (ceiling, not usable) | 100% | 100% | 470 | - |

The same ordering held in every height band (500-800, 800-1200, 1200-1600, 1600-2000 m).

## Why it fails

- **The score cannot find the right tilt.** The right tilt is inside the grid: the cell nearest the truth lands within
  1 sigma on every frame. But the best-scoring cell is on average -1.2 deg in rx and -0.6 deg in ry from the reading,
  scattered by +-1.9 deg, and usually far from the truth.
- **A wider range or a finer step only gives the pick more room to drift.** Points fall steadily as the range grows.
- **Tilt and position are nearly interchangeable.** A tilt error of d mostly shifts the whole flattened photo by
  h x tan(d) (~25 m per degree at 1400 m, ~1 sigma), and the translation search absorbs that shift. What tells tilts
  apart is only the keystone, ~2 px at the frame edge per degree (320 x 256, f = 202 px), which other model errors
  (lens, DEM, scene change) swamp.
- **Yaw is already handled.** The precise check tries 17 turns (-12..12 deg); a finer yaw sweep changes nothing.
- **Time.** One try costs ~35-55 ms. With the tile rule a frame already takes ~7.5 s median, so only ~10-15 tries fit
  under 8 s even if the method had worked.

## Conclusion

Not adopted. The block-fit tilt refinement already in the pipeline (`ppt/search/pipeline.py: _refine_answer`) uses the
right signal: local block shifts, i.e. the keystone measured directly. It is the only tilt correction that beat no
correction here. Its known gap is the sideways (roll) error at 1600-2000 m (`wrong_and_precision_report.md`). That gap
is not closed by searching tilts with the whole-photo score.
