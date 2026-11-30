# Navigation: relgap pipeline

Where to find things in this folder. All links are relative, so they keep working when this whole folder is moved
inside a combined `pipelines/` folder (see [Moving this folder](#moving-this-folder-into-a-combined-pipelines-folder)).

**One-line summary:** thermal drone frame → position on a satellite map, by CFOG (Sobel 3×3) FFT correlation over
start ± 5 km. A frame is refused when the relative gap of the two best coarse scores, (s1 − s2) / s1, is at or below
the threshold (current default **0.197**, set in commit `78de434`; older reports and logs use 0.227).

| I want to… | Go to |
|---|---|
| Understand the pipeline | [README.md](README.md) → *Pipeline* |
| Run it on frames | [code/run_pipeline.ps1](code/run_pipeline.ps1) / [code/run_pipeline.sh](code/run_pipeline.sh), or [code/scripts/run_frame.py](code/scripts/run_frame.py) |
| Score a run | [code/scripts/evaluate.py](code/scripts/evaluate.py) |
| Run it in the cloud | [code/vastai/README_VASTAI.md](code/vastai/README_VASTAI.md) |
| See past results | [run_logs/README.md](run_logs/README.md) |
| Know why a setting is what it is | [design_decisions/](#design-decisions) |
| Pick a test set | [data/test_sets/](#test-sets) |
| Run the tests | `cd code && python -m pytest tests -q` |

---

## Top level

```
ideaforge_relgap_pipeline/
├── README.md            what the pipeline does, install, usage, results
├── NAVIGATION.md        this file
├── code/                everything that runs (package, scripts, tests, cloud runner)
├── data/test_sets/      metadata CSVs only (frames, maps, DEM are not in git)
├── design_decisions/    reports and figures behind every setting
├── run_logs/            outputs of logged runs
└── zips/                built vast.ai zip (git-ignored)
```

## The package: `code/ppt/`

Read in this order to follow one frame through the pipeline:

| Step | File | What it does |
|---|---|---|
| 1. Entry | [code/scripts/run_frame.py](code/scripts/run_frame.py) | CLI: frames folder + metadata CSV → `pred.csv` |
| 2. Orchestration | [code/ppt/search/pipeline.py](code/ppt/search/pipeline.py), [locate.py](code/ppt/search/locate.py) | runs the stages for each frame |
| 3. Camera / flatten | [code/ppt/photo/camera.py](code/ppt/photo/camera.py), [geometry.py](code/ppt/photo/geometry.py), [rectify.py](code/ppt/photo/rectify.py) | undistort, rotate to north-up nadir view |
| 4. Map reading | [code/ppt/maps/geo.py](code/ppt/maps/geo.py), [cache.py](code/ppt/maps/cache.py), [dem.py](code/ppt/maps/dem.py) | GeoTIFF windows, hashed ×2/×4/×8 map cache, DEM ground height |
| 5. Features | [code/ppt/matching/descriptors.py](code/ppt/matching/descriptors.py), [dense.py](code/ppt/matching/dense.py) | CFOG descriptor, FFT correlation |
| 6. Coarse search | [code/ppt/search/area.py](code/ppt/search/area.py) (`area_coarse`), [tiles.py](code/ppt/search/tiles.py) | ±5 km, 9 turns, height bands |
| 7. Refusal | [code/ppt/search/reject.py](code/ppt/search/reject.py) | relgap / tile / absgap / off |
| 8. Fine stage | [code/ppt/search/area.py](code/ppt/search/area.py) (`area_fine`) | rank 1 → ±60 m check → ±250 m re-check |
| 9. Refinement | [code/ppt/photo/refine.py](code/ppt/photo/refine.py) | tilt + position from block matches with DEM |
| 10. Scoring | [code/ppt/scoring.py](code/ppt/scoring.py) | σ-based competition points |
| Device | [code/ppt/device.py](code/ppt/device.py) | CUDA / CPU selection |

## Scripts: `code/scripts/`

**Main (used in every run)**

| Script | Purpose |
|---|---|
| [run_frame.py](code/scripts/run_frame.py) | run the pipeline → predictions CSV |
| [evaluate.py](code/scripts/evaluate.py) | points with / without refusal, height × σ table, Youden point |
| [build_map_cache.py](code/scripts/build_map_cache.py) | build or check the hashed map cache (CPU) |
| [prepare_map.py](code/scripts/prepare_map.py) | prepare a map once before runs |
| [sigma_table.py](code/scripts/sigma_table.py) | height × error-in-σ table |
| [rule_tables.py](code/scripts/rule_tables.py) | points, σ and 2×2 tables of the relgap rule for one dataset |

**Diagnosis of single frames**

| Script | Purpose |
|---|---|
| [diagnose_truth.py](code/scripts/diagnose_truth.py) | why is a frame wrong? scores the true position |
| [diagnose_refine.py](code/scripts/diagnose_refine.py) | does tilt refinement fix per-flight tilt bias? |
| [recall_topk.py](code/scripts/recall_topk.py) | recall@K of the coarse search |
| [top16_record.py](code/scripts/top16_record.py) | where the truth sits among 16 coarse candidates |

**Experiments (do not change the pipeline)**

| Group | Scripts |
|---|---|
| Refused-zone analysis | [refused_zone_properties.py](code/scripts/refused_zone_properties.py), [refused_zone_plane.py](code/scripts/refused_zone_plane.py) |
| Stage-2 release | [stage2_stats.py](code/scripts/stage2_stats.py), [stage2_matrix.py](code/scripts/stage2_matrix.py), [stage2_by_height.py](code/scripts/stage2_by_height.py) |
| 9-direction (dir9) planes | [extract_dir9.py](code/scripts/extract_dir9.py), [extract_dir9_coarse.py](code/scripts/extract_dir9_coarse.py), [dir9_plane.py](code/scripts/dir9_plane.py), [dir9_validate.py](code/scripts/dir9_validate.py), [dir9c_eval.py](code/scripts/dir9c_eval.py), [dir9_fourier_eval.py](code/scripts/dir9_fourier_eval.py), [dir9_figure.py](code/scripts/dir9_figure.py) |
| Plane figures | [plane_matrix.py](code/scripts/plane_matrix.py), [plane_matrices.py](code/scripts/plane_matrices.py) |
| Descriptors / candidates | [descriptor_separation.py](code/scripts/descriptor_separation.py), [extract_candidate_tiles.py](code/scripts/extract_candidate_tiles.py) |
| Other refusal / height | [tile_consensus.py](code/scripts/tile_consensus.py), [height_scale_sweep.py](code/scripts/height_scale_sweep.py) |

## Tools, tests, cloud

| Folder | Contents |
|---|---|
| [code/tools/](code/tools/) | [verify_edge.py](code/tools/verify_edge.py) + [cfog_reference.py](code/tools/cfog_reference.py) (CFOG check against a stand-alone reference), [progress_window.py](code/tools/progress_window.py) / [progress_dir9.py](code/tools/progress_dir9.py) (live progress windows) |
| [code/tests/](code/tests/) | pytest suite on synthetic scenes ([_synth.py](code/tests/_synth.py)); CUDA tests skip without a GPU |
| [code/vastai/](code/vastai/) | [README_VASTAI.md](code/vastai/README_VASTAI.md), [setup.sh](code/vastai/setup.sh), [run_all.py](code/vastai/run_all.py) / [run_all.sh](code/vastai/run_all.sh), [compare_runs.py](code/vastai/compare_runs.py), [make_zips.py](code/vastai/make_zips.py) |

## Test sets

`data/test_sets/` — metadata only. Pass with `--meta ../data/test_sets/<file>` from `code/`.

| Group | Files |
|---|---|
| Smoke | `smoke_10_frames.csv`, `smoke_11_frames_first_is_warmup.csv` |
| Rajasthan by height | `rajasthan_178_frames_100_500m.csv`, `rajasthan_108_frames_500_800m.csv`, `rajasthan_182_frames_800_2000m.csv`, `rajasthan_290_frames_500_2000m.csv`, `rajasthan_32_frames_2000plus.csv`, `rajasthan_500_near_start50m.csv` |
| Changsha | `changsha_360_disc5km.csv`, `changsha_240_700_1500m.csv` |
| Netherlands | `netherlands_874_disc5km.csv` |

## Design decisions

| Topic | Reports |
|---|---|
| **Start here** | [work_log.md](design_decisions/work_log.md), [fine_stage_settings.md](design_decisions/fine_stage_settings.md), [rejection_rule_record.md](design_decisions/rejection_rule_record.md) |
| Refusal rule | [rejection_rule_report.md](design_decisions/rejection_rule_report.md), [rule_0227_500_2000m_report.md](design_decisions/rule_0227_500_2000m_report.md), [wrong_and_precision_report.md](design_decisions/wrong_and_precision_report.md), [tile_consensus_report.md](design_decisions/tile_consensus_report.md) |
| Refused zone / stage 2 | [refused_zone_properties_tables.md](design_decisions/refused_zone_properties_tables.md), [refused_frames_recovery_report.md](design_decisions/refused_frames_recovery_report.md), [stage2_stats_tables.md](design_decisions/stage2_stats_tables.md), [dir9_pca_validation_tables.md](design_decisions/dir9_pca_validation_tables.md), [dir9_fourier_tables.md](design_decisions/dir9_fourier_tables.md) |
| CFOG / features | [CHANGES_FROM_RAW_CFOG.md](design_decisions/CHANGES_FROM_RAW_CFOG.md), [CFOG_Base_Changsha.md](design_decisions/CFOG_Base_Changsha.md), [sobel5_report.md](design_decisions/sobel5_report.md), [stage3_report.md](design_decisions/stage3_report.md) |
| Candidates / fine stage | [top4_cfog_report.md](design_decisions/top4_cfog_report.md), [sobel5_top4_package_report.md](design_decisions/sobel5_top4_package_report.md), [far_mode_offset_test.md](design_decisions/far_mode_offset_test.md), [tilt_search_report.md](design_decisions/tilt_search_report.md) |
| Run reports | [run182_report.md](design_decisions/run182_report.md), [changsha_all_runs_report.md](design_decisions/changsha_all_runs_report.md), [changsha_cfog_runs_report.md](design_decisions/changsha_cfog_runs_report.md) |

## Run logs

See [run_logs/README.md](run_logs/README.md) for the table of runs. Each run folder holds `pred.csv`, optionally
`run.log`, and an `evaluation*/` folder from `evaluate.py`.

---

## Moving this folder into a combined pipelines folder

Every path inside this folder is relative (`code/` ↔ `../data/test_sets/`, links in the markdown files), so the folder
can be moved as one unit without edits. Things to know:

- **Keep the folder whole.** `code/` expects `../data/test_sets/` next to it; don't split `code/` and `data/` apart.
- **Run from `code/`.** Scripts import `ppt` from the current folder, so `cd <pipelines>/relgap/code` first.
- **Git:** this folder is its own repo. Either copy it without `.git` into the combined repo, use `git subtree add`
  to keep history, or keep it as a submodule.
- **Ignored data stays local.** Maps, frames, DEM, map caches and `zips/` are git-ignored; move them by hand if needed.
- **vast.ai** uses its own name: the zip unpacks to `/workspace/ideaforge_relgap/` (`TOP` in
  [make_zips.py](code/vastai/make_zips.py)). This does not depend on the local folder name.

### Index for the parent folder

Copy this into the combined folder's `README.md` and add one row per pipeline:

```markdown
# Pipelines

| Pipeline | Folder | What it does | Entry point | Navigation |
|---|---|---|---|---|
| relgap | [relgap/](relgap/) | thermal frame → map position, CFOG FFT search ±5 km, relgap refusal (≤ 0.197) | `relgap/code/scripts/run_frame.py` | [relgap/NAVIGATION.md](relgap/NAVIGATION.md) |
| <name> | [<folder>/](<folder>/) | <one line> | `<entry>` | [<folder>/NAVIGATION.md](<folder>/NAVIGATION.md) |

Each pipeline folder is self-contained: `cd <folder>/code` (or its own run folder) before running its scripts.
```
