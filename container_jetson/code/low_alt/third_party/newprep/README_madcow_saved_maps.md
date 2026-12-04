# MaDCoW with saved maps -> nadir ortho (option A of PREPROCESSING_REVIEW.md)

`code/nadir.py` is **byte-identical** to the one in `madcow_rect_nadir10.zip`. The only change is upstream of it: MaDCoW's
warp is saved when it runs (one `np.savez_compressed(... map_x, map_y)` line), so nadir.py reads exact maps instead of
rebuilding them (`--maps`).

## Run (10 Dahisar frames are already done in `out/`)
```
python code/run_madcow_saved_maps.py --images <raw dir> --meta meta/metadata.csv --out out [--frames a.png ...]
python code/nadir.py --processed out/frames --maps out/maps --meta meta/metadata.csv --out out/nadir
```
Needs numpy, opencv, torch (MaDCoW), pandas (nadir.py). If pandas is broken against your numpy, run nadir.py through
`python code/pandas_free_runner.py code/nadir.py <same args>` (a tiny stand-in for the 4 pandas calls; nadir.py untouched).
`code/tirpp/` = the 4 modules of the pipeline's `tirpp` that MaDCoW needs (`madcow`, `geometry`, `enhance`, `__init__`).

Chain used: robust normalise (0.1-99.9 %) -> MaDCoW-rect -> **save maps** -> Wallis. No denoiser (add yours before MaDCoW).

## Contents
| Path | What |
|---|---|
| `out/maps/<stem>.npz` | MaDCoW map per frame (`map_x`, `map_y`: MaDCoW pixel -> raw sensor pixel), saved at run time = exact |
| `out/frames/` | MaDCoW-rect + Wallis frames (16-bit) |
| `out/nadir/ortho16, ortho8, mask, results.csv` | north-up nadir ortho + georeference (same format as the old zip) |
| `out/madcow_log.csv` | per-frame MaDCoW solve / save timings |

## Results (10 Dahisar frames, Apple M3 Pro; vs the raw-frame ortho on the same grid)
| Mean | Old zip (rebuilt maps) | This package (saved maps) |
|---|---|---|
| PSNR (dB) | 20.6 | 29.2 |
| SSIM | 0.805 | 0.969 |
| NCC | 0.892 | 0.988 |
| Whole-image shift (m) | 0.19 (worst 0.97) | 0.03 (worst 0.07) |
| Map step | 3.10 s/frame (rebuild) | 0.025 s/frame (save) |
| Ortho step | 0.075 s | 0.054-0.058 s |

MaDCoW solve itself: about 0.4 s/frame (first frame 1.4 s warm-up), paid in both.

## Caveats
- PSNR/SSIM/NCC/shift are agreement with the raw ortho, NOT localisation accuracy (no CFOG/satellite tiles were available).
- This run has no denoiser, the old zip's frames were TIDY-denoised, so part of the PSNR/SSIM gap is not the maps.
- Maps are exact only for frames made by the same run. The old zip's delivered frames came from a different madcow.py
  (measured map of 0abd483e differs from this package's by 1.21 deg rotation, 2.5 px median).
- Timings are not from a T4 or Jetson.
