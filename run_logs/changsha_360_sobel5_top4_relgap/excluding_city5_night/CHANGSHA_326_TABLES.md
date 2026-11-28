# Changsha, city5 night sequence removed: 326 of 360 frames (sobel5, top 4, no DEM)

Removed: train_changsha_city5_300_ortho_night (34 frames, all at 1700 m; 32 of them were wrong when every frame is answered). Same run as run_logs/changsha_360_sobel5_top4_relgap; thresholds applied offline.

## relgap <= 0.197

| Height (frames) | <=1s | 1-2s | 2-4s | 4-8s | >8s wrong | refused % | refused n | within 2s | median err m | score | wrong answered |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 700 m (60) | 55.0 | 5.0 | 0.0 | 0.0 | 8.3 | 31.7 | 19 | 60.0 | 4.1 | 0.413 | 5 |
| 900 m (60) | 33.3 | 3.3 | 1.7 | 0.0 | 16.7 | 45.0 | 27 | 36.7 | 6.7 | 0.025 | 10 |
| 1200 m (60) | 66.7 | 3.3 | 3.3 | 0.0 | 15.0 | 11.7 | 7 | 70.0 | 4.7 | 0.397 | 9 |
| 1500 m (60) | 61.7 | 1.7 | 0.0 | 0.0 | 21.7 | 15.0 | 9 | 63.3 | 6.8 | 0.193 | 13 |
| 1700 m (26) | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 100.0 | 3.6 | 1.000 | 0 |
| 2000 m (60) | 83.3 | 8.3 | 0.0 | 0.0 | 3.3 | 5.0 | 3 | 91.7 | 6.4 | 0.817 | 2 |
| ALL (326) | 63.2 | 4.0 | 0.9 | 0.0 | 12.0 | 19.9 | 65 | 67.2 | 5.0 | 0.419 | 39 |

## relgap <= 0.227

| Height (frames) | <=1s | 1-2s | 2-4s | 4-8s | >8s wrong | refused % | refused n | within 2s | median err m | score | wrong answered |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 700 m (60) | 53.3 | 5.0 | 0.0 | 0.0 | 8.3 | 33.3 | 20 | 58.3 | 3.9 | 0.397 | 5 |
| 900 m (60) | 30.0 | 3.3 | 1.7 | 0.0 | 16.7 | 48.3 | 29 | 33.3 | 6.7 | -0.008 | 10 |
| 1200 m (60) | 66.7 | 3.3 | 3.3 | 0.0 | 13.3 | 13.3 | 8 | 70.0 | 4.6 | 0.430 | 8 |
| 1500 m (60) | 61.7 | 1.7 | 0.0 | 0.0 | 21.7 | 15.0 | 9 | 63.3 | 6.8 | 0.193 | 13 |
| 1700 m (26) | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 100.0 | 3.6 | 1.000 | 0 |
| 2000 m (60) | 83.3 | 8.3 | 0.0 | 0.0 | 3.3 | 5.0 | 3 | 91.7 | 6.4 | 0.817 | 2 |
| ALL (326) | 62.3 | 4.0 | 0.9 | 0.0 | 11.7 | 21.2 | 69 | 66.3 | 5.0 | 0.416 | 38 |

## Answer every frame

| Height (frames) | <=1s | 1-2s | 2-4s | 4-8s | >8s wrong | refused % | refused n | within 2s | median err m | score | wrong answered |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 700 m (60) | 65.0 | 6.7 | 5.0 | 0.0 | 23.3 | 0.0 | 0 | 71.7 | 4.7 | 0.238 | 14 |
| 900 m (60) | 40.0 | 5.0 | 6.7 | 0.0 | 48.3 | 0.0 | 0 | 45.0 | 27.7 | -0.517 | 29 |
| 1200 m (60) | 66.7 | 3.3 | 3.3 | 0.0 | 26.7 | 0.0 | 0 | 70.0 | 5.9 | 0.163 | 16 |
| 1500 m (60) | 61.7 | 1.7 | 0.0 | 3.3 | 33.3 | 0.0 | 0 | 63.3 | 8.6 | -0.040 | 20 |
| 1700 m (26) | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 100.0 | 3.6 | 1.000 | 0 |
| 2000 m (60) | 83.3 | 8.3 | 0.0 | 0.0 | 8.3 | 0.0 | 0 | 91.7 | 6.6 | 0.717 | 5 |
| ALL (326) | 66.3 | 4.6 | 2.8 | 0.6 | 25.8 | 0.0 | 0 | 70.9 | 6.3 | 0.183 | 84 |

## Refusal table (2x2)

| | 0.197: Refused | 0.197: Answered | 0.227: Refused | 0.227: Answered | Total |
|---|---|---|---|---|---|
| Right (<= 2 sigma) | 12 | 219 | 15 | 216 | 231 |
| Wrong (> 8 sigma) | 45 | 39 | 46 | 38 | 84 |
| In between | 8 | 3 | 8 | 3 | 11 |
| Total | 65 | 261 | 69 | 257 | 326 |

Wrong frames caught: 0.197 45/84 = 53.6%, 0.227 46/84 = 54.8%. Right frames refused: 0.197 12/231 = 5.2%, 0.227 15/231 = 6.5%.

## Frames per outcome: answer all -> 0.227 -> 0.197

| Outcome | Points | answer all | 0.227 | 0.197 |
|---|---|---|---|---|
| <= 1 sigma | +10 | 216 | 203 | 206 |
| 1-2 sigma | +6 | 15 | 13 | 13 |
| 2-4 sigma | +3 | 9 | 3 | 3 |
| 4-8 sigma | 0 | 2 | 0 | 0 |
| > 8 sigma wrong | -20 | 84 | 38 | 39 |
| Refused | 0 | 0 | 69 | 65 |
| **Points** | | 597 | 1357 | 1367 |

## Threshold sweep (score)

| t | 0 | 0.05 | 0.1 | 0.15 | 0.197 | 0.227 | 0.25 | 0.3 | 0.35 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Changsha 326 | 0.183 | 0.310 | 0.382 | 0.421 | 0.419 | 0.416 | 0.421 | 0.402 | 0.417 | 0.406 | 0.288 |

AUC right vs wrong 0.863; best possible from the current answers 0.698; at 0.197 0.419; gap 0.279 = wrong answered 39 frames (0.239) + right/in-between refused 20 frames; relgap medians wrong 0.149, right 0.480; wrong frames with relgap > 0.30: 32 of 84.

## Bootstrap of Youden's threshold, 1000 resamples

Full-sample Youden t = 0.3591 (J = 0.562); score at 0.227 = 0.416, at t = 0.433; 19 sequences.

| Resampling | valid | median | 95% interval | contains 0.227 | share t* >= 0.227 | OOB score at own t* | OOB score at 0.227 |
|---|---|---|---|---|---|---|---|
| frames | 1000 | 0.359 | [0.188, 0.421] | yes | 95.8% | 0.400 | 0.419 |
| sequences | 1000 | 0.359 | [0.154, 0.420] | yes | 86.2% | 0.393 | 0.415 |
