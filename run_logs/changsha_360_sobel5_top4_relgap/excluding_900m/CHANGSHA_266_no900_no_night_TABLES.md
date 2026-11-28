# Changsha, 900 m band removed and the city5 night sequence removed: 266 of 360 frames (sobel5, top 4, no DEM)

Removed: all 60 frames at 900 m and the 34 frames of train_changsha_city5_300_ortho_night (1700 m). Same run as run_logs/changsha_360_sobel5_top4_relgap; thresholds applied offline.

## relgap <= 0.197

| Height (frames) | <=1s | 1-2s | 2-4s | 4-8s | >8s wrong | refused % | refused n | within 2s | median err m | score | wrong answered |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 700 m (60) | 55.0 | 5.0 | 0.0 | 0.0 | 8.3 | 31.7 | 19 | 60.0 | 4.1 | 0.413 | 5 |
| 1200 m (60) | 66.7 | 3.3 | 3.3 | 0.0 | 15.0 | 11.7 | 7 | 70.0 | 4.7 | 0.397 | 9 |
| 1500 m (60) | 61.7 | 1.7 | 0.0 | 0.0 | 21.7 | 15.0 | 9 | 63.3 | 6.8 | 0.193 | 13 |
| 1700 m (26) | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 100.0 | 3.6 | 1.000 | 0 |
| 2000 m (60) | 83.3 | 8.3 | 0.0 | 0.0 | 3.3 | 5.0 | 3 | 91.7 | 6.4 | 0.817 | 2 |
| ALL (266) | 69.9 | 4.1 | 0.8 | 0.0 | 10.9 | 14.3 | 38 | 74.1 | 4.8 | 0.508 | 29 |

## relgap <= 0.227

| Height (frames) | <=1s | 1-2s | 2-4s | 4-8s | >8s wrong | refused % | refused n | within 2s | median err m | score | wrong answered |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 700 m (60) | 53.3 | 5.0 | 0.0 | 0.0 | 8.3 | 33.3 | 20 | 58.3 | 3.9 | 0.397 | 5 |
| 1200 m (60) | 66.7 | 3.3 | 3.3 | 0.0 | 13.3 | 13.3 | 8 | 70.0 | 4.6 | 0.430 | 8 |
| 1500 m (60) | 61.7 | 1.7 | 0.0 | 0.0 | 21.7 | 15.0 | 9 | 63.3 | 6.8 | 0.193 | 13 |
| 1700 m (26) | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 100.0 | 3.6 | 1.000 | 0 |
| 2000 m (60) | 83.3 | 8.3 | 0.0 | 0.0 | 3.3 | 5.0 | 3 | 91.7 | 6.4 | 0.817 | 2 |
| ALL (266) | 69.5 | 4.1 | 0.8 | 0.0 | 10.5 | 15.0 | 40 | 73.7 | 4.8 | 0.512 | 28 |

## Answer every frame

| Height (frames) | <=1s | 1-2s | 2-4s | 4-8s | >8s wrong | refused % | refused n | within 2s | median err m | score | wrong answered |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 700 m (60) | 65.0 | 6.7 | 5.0 | 0.0 | 23.3 | 0.0 | 0 | 71.7 | 4.7 | 0.238 | 14 |
| 1200 m (60) | 66.7 | 3.3 | 3.3 | 0.0 | 26.7 | 0.0 | 0 | 70.0 | 5.9 | 0.163 | 16 |
| 1500 m (60) | 61.7 | 1.7 | 0.0 | 3.3 | 33.3 | 0.0 | 0 | 63.3 | 8.6 | -0.040 | 20 |
| 1700 m (26) | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 100.0 | 3.6 | 1.000 | 0 |
| 2000 m (60) | 83.3 | 8.3 | 0.0 | 0.0 | 8.3 | 0.0 | 0 | 91.7 | 6.6 | 0.717 | 5 |
| ALL (266) | 72.2 | 4.5 | 1.9 | 0.8 | 20.7 | 0.0 | 0 | 76.7 | 5.7 | 0.341 | 55 |

## Refusal table (2x2)

| | 0.197: Refused | 0.197: Answered | 0.227: Refused | 0.227: Answered | Total |
|---|---|---|---|---|---|
| Right (<= 2 sigma) | 7 | 197 | 8 | 196 | 204 |
| Wrong (> 8 sigma) | 26 | 29 | 27 | 28 | 55 |
| In between | 5 | 2 | 5 | 2 | 7 |
| Total | 38 | 228 | 40 | 226 | 266 |

Wrong frames caught: 0.197 26/55 = 47.3%, 0.227 27/55 = 49.1%. Right frames refused: 0.197 7/204 = 3.4%, 0.227 8/204 = 3.9%.

## Frames per outcome: answer all -> 0.227 -> 0.197

| Outcome | Points | answer all | 0.227 | 0.197 |
|---|---|---|---|---|
| <= 1 sigma | +10 | 192 | 185 | 186 |
| 1-2 sigma | +6 | 12 | 11 | 11 |
| 2-4 sigma | +3 | 5 | 2 | 2 |
| 4-8 sigma | 0 | 2 | 0 | 0 |
| > 8 sigma wrong | -20 | 55 | 28 | 29 |
| Refused | 0 | 0 | 40 | 38 |
| **Points** | | 907 | 1362 | 1352 |

## Threshold sweep (score)

| t | 0 | 0.05 | 0.1 | 0.15 | 0.197 | 0.227 | 0.25 | 0.3 | 0.35 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Changsha subset | 0.341 | 0.422 | 0.489 | 0.512 | 0.508 | 0.512 | 0.525 | 0.495 | 0.509 | 0.466 | 0.334 |

AUC right vs wrong 0.851; best possible from the current answers 0.755; at 0.197 0.508; gap 0.246 = wrong answered 29 frames (0.218) + right/in-between refused 12 frames; relgap medians wrong 0.242, right 0.496; wrong frames with relgap > 0.30: 24 of 55.

## Bootstrap of Youden's threshold, 1000 resamples

Full-sample Youden t = 0.3476 (J = 0.547); score at 0.227 = 0.512, at t = 0.513; 13 sequences.

| Resampling | valid | median | 95% interval | contains 0.227 | share t* >= 0.227 | OOB score at own t* | OOB score at 0.227 |
|---|---|---|---|---|---|---|---|
| frames | 1000 | 0.349 | [0.251, 0.422] | **no** | 99.0% | 0.467 | 0.509 |
| sequences | 1000 | 0.348 | [0.202, 0.420] | yes | 95.0% | 0.480 | 0.522 |
