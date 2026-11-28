# AADI pipeline: coarse search + relative-gap rule + reverse CFOG

Thermal-UAV photo -> map position (whole-area mode, start point up to 5 km off). Built from the sobel5 / top-4 / relative-gap CFOG
pipeline with **all fine searching and the crop-spread test removed**.

```
photo (raw 16-bit) + its metadata row
  -> pre-processing: camera from the row, height above ground (DEM or metadata altitude), flatten north-up (PPT)
  -> CFOG features (Sobel 5x5)
  -> COARSE search of the whole square (start +- 5 km): peaks s1 >= s2 >= ...
  -> relgap = (s1 - s2) / s1
        relgap >  0.227 : answer = the best coarse peak
        relgap <= 0.227 : reverse CFOG + ZNCC among the top 4 coarse peaks -> answer = the peak whose cut-out patch matches the photo best
```
Every frame is answered. Nothing is trained or fitted; no calibration; no score threshold besides the 0.227 gap.

## Reverse CFOG (ppt/search/reverse_cfog.py)
For each of the top 4 coarse peaks the photo is flattened and turned by the peak's coarse turn, and the map crop under the photo's footprint
(centred on the peak) is cut at the same pixel grid; CFOG features of both. For every pair of peaks (6 pairs): in the window w = n/4
(n = shorter side of the footprint) where the CFOG of the two map crops agree LEAST (lowest local ZNCC, mean over the 9 channels), each peak's
map window (its CFOG) is a template searched in the photo's CFOG (mean-over-channels ZNCC, within +-8 px of the expected place); the higher
score wins the pair. `--select patch` (default): the answer is the peak with the highest mean patch score; `--select wins`: most pair wins.

## Removed on purpose
Precise (fine) window search around the peaks, fine-score minimum (0.10), crop-spread test, +-250 m re-check, tilt / position refinement.
The code of the old stages is still in `ppt/search/area.py` / `pipeline.py` (unused here). The answer is a coarse position, so its precision is
the coarse cell, max(h / fx, (2R + footprint) / 5000) (about the photo's own ground pixel).

## Run
```
pip install -r requirements.txt            # torch with CUDA for the 5 km mode
python scripts/prepare_map.py --map a.tif,b.tif            # once: pre-shrunk map copies (faster coarse search)
python scripts/run_aadi.py --images <frames> --meta <metadata.csv> --map a.tif,b.tif --area-radius 5000 --out pred_aadi.csv [--dem <GLO-30 tiles>]
```
`lat_sc, lon_sc` in the metadata are the search centre (the start point), never the truth. With `lat_gtruth, lon_gtruth` in the metadata the run
prints the score (error <= 1/2/4/8 sigma = +10/+6/+3/0, beyond 8 sigma = -20) and splits it by path.
Output columns: `status, lat, lon, path (coarse_top1 / reverse_cfog / coarse_top1_fallback), relgap, rr_winner (coarse rank of the answered peak),
rr_patch, rr_wins, coarse_gsd, n_coarse, t_coarse, t_reverse, ms, cands ([lat, lon, coarse score, mean patch score]), edge`.

## What is known (read before relying on it)
- This exact pipeline (no fine stage at all) has **not been run end to end on a full dataset yet**. The numbers below come from the earlier version
  of the reverse CFOG, which aligned each candidate with the precise search first.
- Among frames the 0.227 rule refuses, where the right place is among the 4 candidates, the reverse CFOG picked the right one for 49 of 57 on Pokaran
  (800-2000 m; the n/4 window was chosen on those frames, so in-sample) and 23 of 29 on the Netherlands (optical, not tuned there).
- **Frames where the right place is not among the 4 coarse peaks (hopeless frames) are answered wrong** (-20 points each): Pokaran 34 of 91 refused frames,
  Netherlands 70 of 99. Answering all refused frames lost points on both (Pokaran -508, Netherlands -1313, against 0 for refusing them).
  A fixed patch-score threshold to reject them did not transfer between datasets (0.15: Pokaran +about 235 in-sample, Netherlands -803).
  Rejecting the hopeless frames is still open.
- The window n/4 and the +-8 px local search were not tuned on a held-out set.
