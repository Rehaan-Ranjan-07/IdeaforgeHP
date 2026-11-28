# Fine (precise) stage settings, 29 Nov 2026

Code change plus the numbers behind it. Every number below was recomputed from the logs in `run_logs/` (sobel5, top 4,
relgap runs: Rajasthan 182, Rajasthan 108, Changsha 360) with the truth from `data/test_sets/`. **No new pipeline run
has been made with these settings**, so their effect on the score is not measured yet.

## Scope (updated 29 Nov 2026)

**The new fine settings apply to relgap mode (and absgap / off) and to near mode. Tile mode keeps the old settings** (window
max(60, 3·cell + 30) m, 17 turns −12…12° in 1.5° steps, re-check margin 0.03): the tile rule was tuned with them and has not
been re-validated. `Locator` picks the set from `reject_rule` (`legacy_fine = reject_rule == "tile"`, `ppt/search/locate.py`;
`area_fine(..., recheck_margin, window_formula)` in `ppt/search/area.py`). Tile votes and the height sweep use the turns of
whichever set is active. Near mode (no refusal rule) uses the 11 turns (`near_kw`).

## What changed (relgap mode)

| Setting | Before | Now | Code |
|---|---|---|---|
| Precise window | ±max(60, 3·coarse cell + 30) m | fixed **±60 m** | `FINE_WINDOW_M`, `ppt/search/area.py`, `ppt/search/locate.py` |
| Turns of the precise check | 17: −12…12° in 1.5° steps | **11: −10…10° in 2° steps**, walked coarse-to-fine | `FINE_ROTATIONS`, same files |
| Re-check margin | answer moves only if the other spot beats the winner by 0.03 | **no margin**: moves to any higher-scoring spot that passes the score bar and the crop test | `RECHECK_MARGIN = 0.0` |
| Candidates checked | top 4 | top 4 (unchanged) | `topk` |

Unchanged: score bar 0.10, crop limit max(0.5σ, 4 px), re-check radius ±250 m, height sweep (10–50 °C), coarse turns
(9, −12…12° in 3° steps). Near mode also uses the 11 turns (`near_kw`, 29 Nov 2026); its ±70 m search window is unchanged. `tests/test_area.py` has two added checks for the zero margin.

## 1. Window ±60 m, justified with σ

σ = √(8² + (3·max(alt,100)/fx)²) m (the competition's).

| Dataset | frames | σ median | σ range | coarse cell median / max | old window |
|---|---|---|---|---|---|
| Rajasthan 182 (800–2000 m) | 182 | 21.5 m | 14.4–30.3 m | 6.7 / 9.8 m | 60 m |
| Rajasthan 108 (500–800 m) | 108 | 13.0 m | 11.0–14.3 m | 3.4 / 3.9 m | 60 m |
| Changsha 360 | 360 | 11.4 m | 9.0–14.4 m | 2.7 / 4.0 m | 60 m |

- **60 m = 2σ at the highest frames** (2σ = 60.6 m where σ = 30.3 m). Lower frames get 2.6–6.7 σ.
- **The old formula was already 60 m on every logged frame** (3·9.8 + 30 = 59.4 < 60), so the fixed window changes none of the
  logged results. It only removes the dependence on the coarse cell for larger search areas.
- Distance from the coarse peak (best of the top 4, counted when within 2σ of the truth) to the truth:

| Dataset | n | median | p95 | p99 | max |
|---|---|---|---|---|---|
| Rajasthan 182 | 127 | 20.8 m | 43.2 | 50.8 | 56.8 |
| Rajasthan 108 | 100 | 11.9 m | 23.1 | 25.7 | 26.1 |
| Changsha 360 | 274 | 6.0 m | 16.5 | 22.6 | 25.2 |

  This is cut at 2σ by how the frames are counted, so it supports "60 m covers 2σ", not "no frame is farther than 60 m".
- The final answer (refined) stayed within 77 m of the coarse rank-1 peak (Rajasthan 182, 175 frames: mean 16.9 m, p99 68 m);
  the tilt refinement can add a few metres on top of the window.

## 2. Turns −10…10° in 2° steps

The turn of the precise check at the answer, for answers within 2σ of the truth (tile logs `raj182_tiles.csv`, `raj108_tiles.csv`, **deleted on 29 Nov 2026**, so this table can no longer be recomputed):

| | Right answers | Turn range | Beyond ±10° |
|---|---|---|---|
| Rajasthan 182 + 108 | 251 (148 + 103) | **−6.0 … +4.5°** | **0 / 251** |
| Wrong answers (34 + 5) | 39 | | 9 / 39 |

All right answers use a turn well inside ±10°, and none needs one beyond ±7.5°. Turns beyond ±10° occurred only on wrong matches
(the four look-alike candidates `c0–c3` of every frame hit ±12° on 20% of tries, because a wrong place fits any turn).
Cost: the turn resolution is 2° instead of 1.5° (worst case ±1° off the best turn instead of ±0.75°), and the coarse-to-fine
walk starts from −8, −4, 0, 4, 8°. `tilt_search_report.md` found a finer yaw sweep changes nothing.

## 3. No re-check margin

Re-check (±250 m, centred on the winner), actions logged:

| Dataset | confirmed | kept (other spot scored higher, did not pass) | moved |
|---|---|---|---|
| Rajasthan 182 | 148 | 2 | 0 |
| Rajasthan 108 | 95 | 0 | 0 |
| Changsha 360 | 299 | 3 | 0 |

The 2 + 3 kept frames had a higher-scoring spot ahead by 0.001, 0.003 (Rajasthan) and 0.013, 0.051, 0.110 (Changsha). With the
margin removed they move if that spot also passes the score bar and the crop test; the crop spread is not logged, so how many
actually move is unknown (at most 5 of 650 frames). The re-check radius 250 m stays: it is 15–50 × the mean offset (5–17 m)
between the coarse peak and the answer, and the re-check's best spot was a median 0.3–1.9 m from the winner.

## 4. Top 4: recall in the logs (correction)

Share of frames whose true place is among the first K coarse candidates:

| Dataset | K = 1, 2σ | K = 4, 2σ | K = 1, 8σ | K = 2, 8σ | K = 4, 8σ |
|---|---|---|---|---|---|
| Rajasthan 182 | 65.9% | 69.8% | 87.4% | 89.0% | **91.2%** |
| Rajasthan 108 | 92.6% | 92.6% | 100% | 100% | 100% |
| Changsha 360 | 74.4% | 76.1% | 81.4% | 83.9% | **85.0%** |
| Rajasthan 182 + 108 | 75.9% | 78.3% | 92.1% | 93.1% | **94.5%** |

**Top 4 is not above 95% in these logs** (91.2% Rajasthan 182, 94.5% for the two Rajasthan sets together, 85.0% Changsha, all at
8σ). `top4_cfog_report.md` gives the same ceiling (88.5% right with a perfect chooser on Rajasthan 182). Going from top 1 to top 4
adds 3.8 / 0 / 3.6 points at 8σ. Top 4 stays because the extra cost is small and the gain is positive on every set, not because
it reaches 95%.

## 5. Why the fine stage is kept, and where it hurts (relgap rule, same runs)

Answer = fine result (current) against answer = coarse rank-1 peak (emulated from the logged `cands`); the refused set is the
same because relgap reads coarse scores only. Score = % of maximum.

| Dataset | with fine | coarse rank 1 only | answer on a different candidate than rank 1 (>250 m) |
|---|---|---|---|
| Rajasthan 182 | 0.536 (≤1σ 35.2%) | 0.418 (≤1σ 17.6%) | 7 / 182 |
| Rajasthan 108 | 0.753 | 0.789 | 4 / 108 |
| Changsha 360 | 0.377 (38 confident wrong) | 0.657 (0 wrong) | 77 / 360 |

The refinement is what gives precision at 800–2000 m. The candidate chooser (score bar 0.10 + crop test, which overrides coarse
rank 1) is what costs points on Changsha and on 4 Rajasthan 108 frames. These constants (0.10, 0.5σ / 4 px, 0.03, ±250 m) were
carried over from the raw CFOG pipeline (`CHANGES_FROM_RAW_CFOG.md`); no fitting run for them is on record.

## Limits

- Nothing re-run: the window change is a no-op on the logs; the turns and the margin are not measured end to end.
- `tests/test_area.py`: run later the same day in the `ideaforge` conda env, all tests pass (see section 6).
- The experiment scripts that repeat the precise check (`tile_consensus.py`, `diagnose_truth.py`, `diagnose_refine.py`,
  `extract_dir9.py`, `height_scale_sweep.py`, `descriptor_separation.py`, `extract_candidate_tiles.py`) keep the **old** window
  formula and `ROTATIONS_WIDE` (17 turns), because they replicate the tile-mode precise check. `ROTATIONS_WIDE` stays in `area.py` for them.
- Logs deleted 29 Nov 2026: `run_logs/changsha_360_base_sobel5_grad1.5_older_runs/`, `run_logs/descriptor_separation/`, and the data
  logs of `run_logs/tile_consensus/` (`*_tiles.csv`, `*_features.csv`, `run.log`, `run_all_frames.log`; its scripts, frame lists
  and `*.md` tables stay). `tile_consensus_report.md` and `tables.md` cite those runs and cannot be regenerated without a re-run.
- Recall and offsets use the logged coarse candidates and the truth positions; the DEM-corrected height was not used for σ.

## 6. Winner = coarse rank 1 in relgap mode, no height sweep (29 Nov 2026, later the same day)

**Code change, relgap / absgap / off only** (tile mode unchanged: `legacy_fine`, top-K check, old winner rule, height sweep).
`area_fine(..., winner="rank1")`, set by `Locator` when the rule is not `tile`:

1. Winner = coarse rank 1 (the first candidate in coarse order that is not below ground). No other candidate is precise-checked.
2. Precise check of the winner only: ±60 m, 11 turns. Accepted without the score bar or crop test. A failed match keeps the
   coarse peak position (fine score −inf, so the re-check can still move it).
3. ±250 m re-check **always** runs around it. Guarded move (`recheck_decision`, unchanged): only to a spot beyond "near" that
   scores higher and passes the 0.10 bar and the crop test, no margin.
4. Tilt + position refinement (DEM terrain, accepted within ±60 m) gives the answer.
5. **No height sweep.** `--height-temps` is ignored outside tile mode (a note is printed); `height_T/f/scores` are logged as off.

Removed in this mode: precise checks of ranks 2–4, the winner choice by score bar + crop test, the `no_pass` path.
`decided_by` = `rank1`; `n_checked` = 1; `topk` only sets how many coarse peaks are logged in `cands` (relgap still reads s1, s2).

### Frames expected to change (from the logs, before any run)

| Dataset | old winner ≠ rank 1 | old `no_pass` (now get the re-check) | either | old answer on switched frames | rank-1 peak on switched frames |
|---|---|---|---|---|---|
| Rajasthan 182 | 7 | 32 | 39 / 182 | 1 right, 6 wrong | 2 right, 2 mid, 3 wrong |
| Rajasthan 108 | 4 | 13 | 17 / 108 | 4 wrong | 2 right, 2 mid |
| Changsha 360 | 77 | 58 | 135 / 360 | 76 wrong, 1 mid | 34 right, 16 mid, 27 wrong |

(right ≤ 2σ, wrong > 8σ, mid between; "rank-1 peak" = the coarse position before the precise check / re-check.) The other
frames keep the same winner. Their position can still change by the re-check or the refinement, and the height sweep is gone;
the sobel5 logs used here were made without the sweep, so they are comparable.

**Tests:** the full suite passes in the `ideaforge` conda env (58 passed, `KMP_DUPLICATE_LIB_OK=TRUE` as in
`run_pipeline.ps1`), including the new `test_rank1_*` and `test_winner_mode_is_checked` (synthetic look-alike scenes).
**Not measured yet:** no pipeline run on real frames with this code. The full check is a relgap run on Rajasthan 182 / 108 and
Changsha, compared with the logs above using `sigma_table.py` / `evaluate.py`.

## 7. Hand-set constants: derived on Rajasthan only, transferred unchanged

The fine-stage and refinement constants are hard-set, and they were derived **only from Rajasthan** data:

- fine score bar 0.10
- crop limit max(0.5σ, 4 px)
- ±250 m re-check
- ±60 m window and the turn range
- tilt refinement: prior 3°, max deviation 4°, accepted only if the block-fit rms drops below 0.7 × the rms with the
  metadata tilt (`ppt/search/pipeline.py: _refine_answer`)
- relgap threshold 0.227 (Youden's J on Rajasthan 182)

None of them was refitted for the other datasets. The pipeline with these constants, applied unchanged, still worked on
both unseen datasets (score before → after the relgap rule, from `ppt/search/reject.py` and `rejection_rule_record.md`):

| Dataset | Type | Score, answer all → relgap 0.227 | Wrong answers |
|---|---|---|---|
| Rajasthan 182 (fit set) | thermal vs satellite | 0.361 → 0.551 | 29 → 1 |
| Changsha 360 (unseen) | synthetic | 0.397 → 0.676 | 62 → 0 |
| Netherlands 874 (unseen) | optical vs optical map of the opposite season, no DEM | 0.737 → 0.883 | 73 → 0 |

So although they are hard-fit, the constants carried over from Rajasthan to a synthetic set and to an optical set without
refitting. These runs test the pipeline as a whole, not each constant on its own, and they used the settings before
29 Nov 2026 (base CFOG, top-4 chooser).

## 8. Tile pipeline gets the same fine stage (29 Nov 2026, later the same day)

The split by refusal rule (`legacy_fine`) is removed: **every rule now runs the fine stage of section 6.**

| | tile mode before | tile mode now (= relgap mode) |
|---|---|---|
| Candidates precise-checked | top 4 | coarse rank 1 only |
| Winner | first to pass score bar 0.10 + crop test | coarse rank 1, no re-ranking |
| Window / turns | max(60, 3·cell + 30) m / 17 turns (−12…12°, 1.5°) | fixed 60 m / 11 turns (−10…10°, 2°) |
| ±250 m re-check | only if a candidate passed, margin 0.03 | always, guarded move (bar + crop test), no margin |
| Tilt + position refinement | yes | yes |
| Height sweep | on (10–50 °C), on the chosen winner | **on (10–50 °C), on the single rank-1 winner** |
| Tile consensus (refusal) | ≥ 4/9 votes within 2σ, around the swept answer | unchanged rule; votes around the swept rank-1 answer with the 60 m window and 11 turns |

**Height sweep by rule:** tile rule = on (on the single winner, before the tile votes); relgap / absgap / off = off
(section 6). An earlier edit the same day had switched it off for tile mode too; it was put back.

Code: `Locator.fine_kw` has `winner="rank1"` for every rule. `Locator.sweep` is true only for the tile rule;
`run_frame.py --height-temps` defaults to 10,20,30,40,50 and is ignored (with a note) for the other rules.
`area_fine(winner="checked")`, `window_formula` and `LEGACY_RECHECK_MARGIN` stay in `area.py` for the tests and old scripts only.

**Not measured:** the tile bar (4/9, 2σ) was chosen with the old top-4 chooser. The votes now come from the rank-1 answer
(swept, 60 m, 11 turns), so the tile results need a new run before they are trusted.

## 9. Hashed map cache (`--map-cache`, 29 Nov 2026)

**What:** pre-shrunk copies ×2, ×4 and ×8 of each map file, written on the PC once, on the CPU
(`scripts/build_map_cache.py`, `ppt/maps/cache.py`):

- **Copies:** `<map dir>/map_cache/<stem>.x2.tif`, `.x4.tif`, `.x8.tif`. Each is an exact k×k mean of the map, rounded to
  the map dtype; nodata pixels are left out of the mean, as GDAL `average` does.
- **Hash file:** `<map dir>/map_cache/<stem>.cache.json` records the SHA-256, size, pixel size and dimensions of the
  source map, the method, `CACHE_VERSION`, and the SHA-256 and size of every copy.

**Use:** `run_frame.py --map-cache` / `Locator(map_cache=True)` / `open_map(paths, cache=True)`. At start every source map
and copy is re-hashed and compared. A missing cache, a different map, an older version or an edited copy raises
`CacheError` and the run stops; there is no fallback to the full map. Each window is read from the coarsest copy with
pixel × 1.25 ≤ window pixel (the decimation rule of the full read), through the unchanged read + warp code. `map_levels`
in `pred.csv` logs the windows read per pixel size for every frame. Without the flag nothing changes.

| Map | Copies (m) | Cache size | Source SHA-256 |
|---|---|---|---|
| Rajasthan `BAND.base.tif` | 1.12 / 2.24 / 4.48 | 363 MB | `77023e1e9cac…` |
| Rajasthan `BAND.base.relief.tif` | 1.12 / 2.24 / 4.48 | 358 MB | `61a5bc74e024…` |
| Changsha `ref-007_0p6m.tif` | 1.20 / 2.40 / 4.80 | 202 MB | `b9c4459083d1…` |

Build time on the laptop CPU: 65 + 74 + 30 s.

**Measured** (1 Rajasthan frame, 1173 m, CPU only):

| | full read | map cache |
|---|---|---|
| relgap: map read / frame time | 5.3 s / 27.9 s | 0.1 s / 18.8 s |
| tile: map read / frame time | 5.3 s / 50.3 s | 0.1 s / 33.8 s |
| answer moved | | 0.85 m (relgap), 0.69 m (tile) |

Every window of that frame came from the 4.48 m copy. Answers are not bit-identical to the full read (double averaging,
rounding), so cache runs are not directly comparable with older logs. One frame is not a measurement of accuracy; the
vast.ai runs give the full numbers.

## 10. vast.ai package with full observability (29 Nov 2026)

`zips/ideaforge_vastai_both_pipelines.zip` plus 8 data zips (`code/vastai/README_VASTAI.md`):

- **Runs:** `vastai/run_all.py` runs tile and relgap on Rajasthan 290, Changsha 360, Rajasthan 178 (100–500 m) and
  Rajasthan 32 (2000 m+), with the map cache, resumable.
- **Stops on failure:** a failing run stops the runner with its exit code. The logs are archived first; nothing is
  swallowed.
- **Logs per frame:** `pred.csv`, about 75 columns, adds winner rank / source, re-check near limit / crop, refinement
  accepted / shift / blocks / tilt change, height at the answer, σ, map levels, wall time and GPU peak. `trace.jsonl` holds
  every stage of every frame, including every coarse candidate's precise check with all its turn tries.
- **Logs per run:** `run.log`, `run_info.json`, `evaluate.py` output, sigma / 2×2 tables.
- **Logs for the whole job:** `manifest.json` (code hashes, versions, data and cache hashes), `pip_freeze.txt`,
  GPU / host samples every 10 s, `REPORT.md` with tile vs relgap and the subsets of the earlier logs.
- **Upload checks:** `setup.sh` checks every uploaded zip against `vastai/zip_manifest.json` (size + SHA-256) before
  unpacking, then checks all inputs and runs the tests.
- **`--fine-stage`** (added by another session) now works: `auto` = rank 1 for every rule, `checked` = the old top-K
  chooser. `--continue-on-error` was removed again: frame errors stop the run (finished frames are saved first, and
  `--resume` continues).

**Laptop checks, CPU only (the laptop GPU is not used):**

- **Tests:** 56 pass, 6 skip because they need CUDA.
- **Pipelines:** both run end to end on CPU.
- **Dry run:** `setup.sh` passes its data / input / `verify_edge` checks in a vast-style folder.
- **Native crashes:** this Windows env had intermittent access violations, three in one day. The same tests passed on
  rerun; the last crash was inside `numpy.stack`. The likely cause is the two OpenMP runtimes the env loads (hence
  `KMP_DUPLICATE_LIB_OK`) or the hardware. vast.ai (Linux, pip wheels) runs the full test suite in `setup.sh` before any
  run.
