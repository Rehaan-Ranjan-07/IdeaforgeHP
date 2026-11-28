<!-- Copied into ideaforge_sobel5_top4_youdenStat on 25 Nov 2026 as a record. File paths inside refer to the original repo (ideaforge_pipeline) unless they point into runs/. -->

# Work log (up to 24 Nov 2026, 15:00)

Short timeline of what was done, what is running, and what waits on a decision. Details live in
`docs/RESEARCH.md` (numbered sections), `docs/high_altitude_notes.md` and `docs/stage3_report.md`.

## Timeline

| Date | Work | Where it is written up |
|---|---|---|
| up to 8 Nov | PPT flattening tested on the organisers' 500 Navi Mumbai LWIR frames. CFOG whole-picture matcher adopted, which was the big win. Mid-term zip delivered on 8 Nov. | RESEARCH s.1–23, `docs/midterm_report.md` |
| 8–10 Nov | Final phase: 5 km whole-area search (`ppt/search/area.py`), research into the final map, Jetson and high altitude, calibration-free near mode, organiser answers, latency work. Wide headings in 5 km mode took the score from 0.863 to 0.974 on all 500 dev frames. | RESEARCH s.24–46, `docs/PIPELINE.md` |
| 22 Nov | First commit (`16a6a0c`). High-altitude work on 500 Rajasthan/Pokaran desert frames (100–2017 m). The Navi Mumbai calibration does not transfer, and the old gates refuse correct answers. Errors grow with altitude. One self-similar 2 km stretch fails. | `docs/high_altitude_notes.md`, `docs/high_altitude_worklog.md`, `results/rajasthan/alt_high/` |
| 23 Nov | Repo reorganised into `ppt/{photo,maps,matching,search}` and `scripts/{eval,experiments,prep,runs,tools}`, with the alt_high work merged in (`d1981ce`). | commit `d1981ce` |
| 23 Nov | **Camera calibration removed** everywhere: each photo now uses only its own metadata row and the DEM. Per-photo heading and scale tries replace it. | RESEARCH s.47, README |
| 23 Nov | **Final rejection removed**: every estimate is answered. The old rule's verdict is still logged in `gate_pass` and `reject_reason`. | README, PIPELINE s.2.6 |
| 23 Nov | **Offset test suite built**: offsets of 50 m, 400 m, 1 km, 2–3 km, 5 km and 10 km, each searched in a ±2.5 km square. The scripts are `make_offset_sets.py`, `run_offset_suite.py` and `offset_report.py`. | stage3 s.2.1 |
| 23 Nov | Environment issue found: torch and rasterio abort without `KMP_DUPLICATE_LIB_OK=TRUE`. It comes from the env, not the code. | memory note |
| 23–24 Nov | **Stage 3, why the results are poor:** P1 weak texture against noise, P2 vignette shading, P3 fixed corner blobs and column stripes, P4 corners over-weighted after flattening. | stage3 s.3 |
| 23–24 Nov | **Stage 3, approach 2 (edge kernels):** built as switchable flags. The default is bit-identical to the original, and all 62 tests pass. Near mode was measured on raw, 8-bit scaled and undistorted frames. | stage3 s.4 |
| 24 Nov | **Stage 3, approach 1 (vignette):** analysed, not built by decision. The write-up covers per-frame detection, a hurt check and options V1–V7. | stage3 s.5 |
| 24 Nov | **Test defined:** the 214 frames at 800 m and above, a random 1–5 km start, far mode only, with a height × error-in-σ table. `height_sigma_table.py` and `progress_bar.ps1` were added for it. | stage3 s.4.6 |
| 25 Nov | **Rejection rule from the coarse CFOG scores:** top-4 plots, gap (s1 − s2) as the best measure (AUC 0.95), points-aware threshold, validated unchanged on Changsha (0.397 → 0.676) and the Netherlands logs (0.737 → 0.883). Stand-alone pack: `rejection_rule_pack.zip`. | `docs/rejection_rule_report.md`, `docs/rejection_rule_record.md`, `docs/top4_cfog_report.md` |

## Key numbers so far

**Near mode (start ≤ 50 m), 500 Rajasthan frames, every estimate answered**

| Variant | Score | Δ vs base (95% CI) | Wrong (> 8σ) |
|---|---|---|---|
| base (1 px blur, Sobel 3) | 0.770 | — | 3 |
| grad1.5 | **0.789** | +0.019 (+0.003 … +0.037) | 1 |
| sobel5 | 0.780 | +0.010 (+0.003 … +0.019) | 3 |
| grad2 / grad3 / pool1.6 | 0.775 / 0.756 / worse | not better | — |

- In near mode, blur helps clean, strongly textured frames and hurts noisy ones. This is the opposite of hypothesis P1, so `--edge-adaptive` as built points the wrong way.
- 8-bit scaled frames match raw frames. Undistorted copies are worse with the current code (−0.021).
- 1600–2100 m is the weak band whatever the kernel: only 47–77% of frames land within 2σ.

**Far mode, random 1–5 km start, ±2.5 km square** (all heights, stopped after 20 of 500 frames): the truth was inside the square for 10 frames, and those scored 0.770 with 90% within 2σ. Every frame with the truth outside the square is a forced > 8σ answer (−20).

## Running now (24 Nov, 14:56)

- `run_offset_suite.py --tag far_1to5km_alt800 --only off1000_5000`: base settings with the precomputed feature map, on the 214 frames at 800 m and above, random 1–5 km start. It was at **144/214**, about 10 s per frame, so roughly 12 min were left.
  - Output: `results/rajasthan/offsets/far_1to5km_alt800/`
  - Watch it: `scripts/eval/progress_bar.ps1`
- **When it finishes:** run `offset_report.py --tag far_1to5km_alt800`, then `height_sigma_table.py --run results/rajasthan/offsets/far_1to5km_alt800`. The automatic `height_sigma` call already failed with "no per_frame.csv" (`height_sigma.log`) because it ran before the report existed.
- **Stopped part-way:**
  - `edge_variants/area_off1000_5000_800up`, base at 54/214, live pooled coarse features;
  - `edge_variants/area_off1000_5000`, all heights.
  - Both resume with `--resume`.
- **Stale:** the summary of `docs/stage3_report.md` still says the edge-variant 800up run is "running".

## Not committed

Everything after `d1981ce` is uncommitted:
- the calibration removal;
- the rejection removal;
- the edge-kernel code (`ppt/matching/dense.py`, `ppt/search/area.py`, `ppt/photo/quality.py`, `run_frame.py` flags);
- the offset and edge-variant eval scripts;
- the test updates;
- the docs;
- the new offset sets (`data/test_rajasthan/meta/offsets*/`) and results.

## Open items

| Item | State | Waits on |
|---|---|---|
| Far-mode table at 800 m and above, for base | running | about 12 min |
| The same test for sobel5 and grad1.5 | not run | base result, and whether a kernel matters in far mode |
| Screen A leftovers: `multi2`, `adaptive` | not run | — |
| Full offset suite (`--tag v1`, all 6 offsets × 500 frames) | not run | hours of runtime |
| Kernel split: original kernel in the coarse step, 1.5 px or Sobel 5 only in the fine step | idea | a kernel effect showing up in far mode |
| Approach 1, vignette (V1–V7) | analysed, not built | **user decision** |
| Item 4, new rejection rule (target: under 1% of cases rejected) | not started | **user satisfied with the model first** |
| 5 km mode re-measured calibration-free on the Navi Mumbai dev set | not done | — |
| Commit the uncommitted work | — | **user** |
