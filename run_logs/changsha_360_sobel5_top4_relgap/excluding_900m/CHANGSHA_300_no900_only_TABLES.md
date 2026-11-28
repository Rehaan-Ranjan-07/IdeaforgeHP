# Changsha, 900 m band removed: 300 of 360 frames (sobel5, top 4, no DEM)

Removed: all 60 frames at 900 m. Same run as run_logs/changsha_360_sobel5_top4_relgap; thresholds applied offline.

## relgap <= 0.197

| Height (frames) | <=1s | 1-2s | 2-4s | 4-8s | >8s wrong | refused % | refused n | within 2s | median err m | score | wrong answered |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 700 m (60) | 55.0 | 5.0 | 0.0 | 0.0 | 8.3 | 31.7 | 19 | 60.0 | 4.1 | 0.413 | 5 |
| 1200 m (60) | 66.7 | 3.3 | 3.3 | 0.0 | 15.0 | 11.7 | 7 | 70.0 | 4.7 | 0.397 | 9 |
| 1500 m (60) | 61.7 | 1.7 | 0.0 | 0.0 | 21.7 | 15.0 | 9 | 63.3 | 6.8 | 0.193 | 13 |
| 1700 m (60) | 43.3 | 0.0 | 0.0 | 0.0 | 0.0 | 56.7 | 34 | 43.3 | 3.6 | 0.433 | 0 |
| 2000 m (60) | 83.3 | 8.3 | 0.0 | 0.0 | 3.3 | 5.0 | 3 | 91.7 | 6.4 | 0.817 | 2 |
| ALL (300) | 62.0 | 3.7 | 0.7 | 0.0 | 9.7 | 24.0 | 72 | 65.7 | 4.8 | 0.451 | 29 |

## relgap <= 0.227

| Height (frames) | <=1s | 1-2s | 2-4s | 4-8s | >8s wrong | refused % | refused n | within 2s | median err m | score | wrong answered |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 700 m (60) | 53.3 | 5.0 | 0.0 | 0.0 | 8.3 | 33.3 | 20 | 58.3 | 3.9 | 0.397 | 5 |
| 1200 m (60) | 66.7 | 3.3 | 3.3 | 0.0 | 13.3 | 13.3 | 8 | 70.0 | 4.6 | 0.430 | 8 |
| 1500 m (60) | 61.7 | 1.7 | 0.0 | 0.0 | 21.7 | 15.0 | 9 | 63.3 | 6.8 | 0.193 | 13 |
| 1700 m (60) | 43.3 | 0.0 | 0.0 | 0.0 | 0.0 | 56.7 | 34 | 43.3 | 3.6 | 0.433 | 0 |
| 2000 m (60) | 83.3 | 8.3 | 0.0 | 0.0 | 3.3 | 5.0 | 3 | 91.7 | 6.4 | 0.817 | 2 |
| ALL (300) | 61.7 | 3.7 | 0.7 | 0.0 | 9.3 | 24.7 | 74 | 65.3 | 4.8 | 0.454 | 28 |

## Answer every frame

| Height (frames) | <=1s | 1-2s | 2-4s | 4-8s | >8s wrong | refused % | refused n | within 2s | median err m | score | wrong answered |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 700 m (60) | 65.0 | 6.7 | 5.0 | 0.0 | 23.3 | 0.0 | 0 | 71.7 | 4.7 | 0.238 | 14 |
| 1200 m (60) | 66.7 | 3.3 | 3.3 | 0.0 | 26.7 | 0.0 | 0 | 70.0 | 5.9 | 0.163 | 16 |
| 1500 m (60) | 61.7 | 1.7 | 0.0 | 3.3 | 33.3 | 0.0 | 0 | 63.3 | 8.6 | -0.040 | 20 |
| 1700 m (60) | 46.7 | 0.0 | 0.0 | 0.0 | 53.3 | 0.0 | 0 | 46.7 | 242.0 | -0.600 | 32 |
| 2000 m (60) | 83.3 | 8.3 | 0.0 | 0.0 | 8.3 | 0.0 | 0 | 91.7 | 6.6 | 0.717 | 5 |
| ALL (300) | 64.7 | 4.0 | 1.7 | 0.7 | 29.0 | 0.0 | 0 | 68.7 | 6.6 | 0.096 | 87 |

## Refusal table (2x2)

| | 0.197: Refused | 0.197: Answered | 0.227: Refused | 0.227: Answered | Total |
|---|---|---|---|---|---|
| Right (<= 2 sigma) | 9 | 197 | 10 | 196 | 206 |
| Wrong (> 8 sigma) | 58 | 29 | 59 | 28 | 87 |
| In between | 5 | 2 | 5 | 2 | 7 |
| Total | 72 | 228 | 74 | 226 | 300 |

Wrong frames caught: 0.197 58/87 = 66.7%, 0.227 59/87 = 67.8%. Right frames refused: 0.197 9/206 = 4.4%, 0.227 10/206 = 4.9%.

## Frames per outcome: answer all -> 0.227 -> 0.197

| Outcome | Points | answer all | 0.227 | 0.197 |
|---|---|---|---|---|
| <= 1 sigma | +10 | 194 | 185 | 186 |
| 1-2 sigma | +6 | 12 | 11 | 11 |
| 2-4 sigma | +3 | 5 | 2 | 2 |
| 4-8 sigma | 0 | 2 | 0 | 0 |
| > 8 sigma wrong | -20 | 87 | 28 | 29 |
| Refused | 0 | 0 | 74 | 72 |
| **Points** | | 287 | 1362 | 1352 |

## Threshold sweep (score)

| t | 0 | 0.05 | 0.1 | 0.15 | 0.197 | 0.227 | 0.25 | 0.3 | 0.35 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Changsha subset | 0.096 | 0.297 | 0.407 | 0.454 | 0.451 | 0.454 | 0.465 | 0.439 | 0.452 | 0.413 | 0.296 |

AUC right vs wrong 0.899; best possible from the current answers 0.676; at 0.197 0.451; gap 0.225 = wrong answered 29 frames (0.193) + right/in-between refused 14 frames; relgap medians wrong 0.075, right 0.492; wrong frames with relgap > 0.30: 24 of 87.

## Bootstrap of Youden's threshold, 1000 resamples

Full-sample Youden t = 0.2509 (J = 0.650); score at 0.227 = 0.454, at t = 0.465; 14 sequences.

| Resampling | valid | median | 95% interval | contains 0.227 | share t* >= 0.227 | OOB score at own t* | OOB score at 0.227 |
|---|---|---|---|---|---|---|---|
| frames | 1000 | 0.315 | [0.155, 0.415] | yes | 85.1% | 0.432 | 0.452 |
| sequences | 1000 | 0.319 | [0.155, 0.420] | yes | 78.5% | 0.432 | 0.459 |
