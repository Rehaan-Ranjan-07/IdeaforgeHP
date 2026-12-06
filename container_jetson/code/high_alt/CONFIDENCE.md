# Confidence of an answer (high_alt 8.1.0, from final_highalt v2; OFF by default)

NOTE (9.0.0, 10.0.0): the audit below was made with the pre-processing WITHOUT CLAHE (Wallis only); CLAHE (10.0.0: on the Wallis output) is now on by default, so the tile consensus can shift: re-check the
calibration on a CLAHE run before relying on the numbers.

In this container the confidence below is used only when serve's setting `confidence` is on (`HIGH_ALT_CONF=1`); by default the RESULT
confidence is the plain tile consensus clipped to [0, 1] (serve 7.2.0). Answers never depend on it. The text below is the package's
CONFIDENCE.md; its paths refer to the package (`ppt/search/confidence.py` = `runner/confidence.py` here, `ppt/search/tiles.py` = `runner/tiles.py`;
`scripts/run_frame.py`, `scripts/evaluate.py` and `tools/confidence_audit.py` are not ported, see CHANGELOG 8.1.0).

`pred.csv` has a new column `confidence` in [0, 1]: the probability that the returned position is within 2 PS sigma of the truth
(sigma = sqrt(8^2 + (3 GSD)^2), the problem statement's own altitude-aware tolerance, so the number means the same at 100 m and at 3000 m).

```
confidence = clip(tile_cons, 0.02, 0.99)          answer from coarse rank 1 (the default)
confidence = min(confidence, 0.5)                 answer from coarse rank 2..topk (cand_fallback, opt-in, OFF in the final settings)
confidence = NaN                                  no answer position (a plain no_match; write the row without a confidence)
```
`tile_cons` = share of the valid tiles of the photo that, searched on their own +-250 m around the answer, vote within 2 sigma of it (`ppt/search/tiles.py`).
The same number drives the refusal rule (refuse if < 5/9), so the answer / refuse decision and the reported confidence agree. Refused frames get a
confidence too (of their would-be answer): the harness keeps a `no_match` position + confidence for its records but never scores them.
Code: `code/ppt/search/confidence.py`; written by `scripts/run_frame.py`; calibration report in `scripts/evaluate.py` (reliability table, Brier, ECE; works on older logs);
re-check on any new labelled run with `tools/confidence_audit.py`; tests in `tests/test_confidence.py`.

## Why this and not a fitted model
No constant is fitted. The ends of the range come from rules: cap 0.99 = the pooled hit rate of frames with every tile agreeing (0.993 on 1810 frames of 4 datasets,
95 % Wilson 0.988-0.996; a look-alike can fool all tiles at once, so never 1.0); floor 0.02 = hit rate of frames with consensus <= 0.3 (2 of 122).
Audit (full output in `ante/logs/confidence_audit_20261206_1030/`): Pokhran 500, Changsha 360, Dahisar 500, Netherlands 874 (other country, no DEM, older config),
leave-one-dataset-out:
| | Brier | ECE |
|---|---|---|
| this rule, pooled 2234 frames | 0.021 | 0.024 (per dataset 0.02-0.046) |
| logistic / isotonic fitted on the other datasets (tile offset spread, runner-up margin, match score, valid tiles, tile peak ratio, re-check shift) | 0.022-0.025 | 0.028-0.042 |
Paired bootstrap: no fitted model is significantly better (the 95 % interval of the Brier difference includes 0). Altitude extrapolation (train low, test high): train < 1000 m,
test >= 1000 m (1305 frames) the rule was better (ECE 0.022 vs 0.026-0.028); train < 1500 m, test >= 2000 m (550 frames) Brier was equal (0.014 vs 0.012-0.014) but the fitted models had
a lower ECE (0.008-0.011 vs 0.019), i.e. the rule is slightly over-cautious in the middle bins at very high altitude. Altitude as a feature had opposite signs in Changsha and Netherlands (confounded) and was dropped; parameter-free discounts for fewer
valid tiles (k/9, k/(n+1)) were clearly worse.
Reliability (hit rate within 2 sigma, all four datasets pooled): consensus 1.0 -> 99.3 % (1810 frames); 0.7-0.9 -> 94 % (210); 0.5-0.7 -> 78 % (49); 0.3-0.5 -> 28 % (43); <= 0.3 -> 1.6 % (122).
Break-even of the scoring (+9.4 average for a right answer, -20 for a far one) is about 0.68, and the 5/9 bar sits where the calibrated confidence is 0.6-0.7.

## Limits (read before relying on it)
- Four datasets of one pipeline family; the bins 0.3-0.7 hold only 92 frames and differ between datasets (hit rate 0.0 to 1.0). Re-run `tools/confidence_audit.py` on every new labelled set.
- 10 of the 12 misses with all tiles agreeing are 2.0-2.9 sigma (still +3 / +6 points); only 1 of 1810 was a far (> 8 sigma) wrong fix. The confidence says "probably within 2 sigma",
  not how close; it does not separate frames inside the top bin (80 % of frames).
- Fallback answers (rank 2+) are too rare to calibrate (2 in 874, both wrong): capped at 0.5.
- The harness does not score `confidence` (optional, [0, 1]); a `match` line is `RESULT,<filename>,match,<lat>,<lon>,<confidence>` (this repo writes pred.csv; the container wrapper
  that prints RESULT lines must copy the column).
