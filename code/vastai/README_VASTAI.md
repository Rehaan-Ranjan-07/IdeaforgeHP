# vast.ai: both pipelines (tile, relgap) on every dataset, with full logs

## What runs

`vastai/run_all.py` runs 8 runs in this order, each resumable:

| # | Dataset | Frames | Heights | Map / DEM |
|---|---|---|---|---|
| 1, 2 | rajasthan_290 | 290 | 500–2000 m | Rajasthan 2 tiles + DEM |
| 3, 4 | changsha_360 | 360 | 700–2000 m | Changsha ref-007, no DEM |
| 5, 6 | rajasthan_178 | 178 | 100–500 m | Rajasthan 2 tiles + DEM |
| 7, 8 | rajasthan_32 | 32 | 2000 m+ | Rajasthan 2 tiles + DEM |

Each dataset runs with `tile`, then `relgap`.

Both pipelines use the fine stage of `design_decisions/fine_stage_settings.md`, plus these common settings:

- Sobel 3×3 kernel, 5 km search.
- Top 4 coarse peaks logged.
- **Hashed map cache** (`--map-cache`). Every map and copy is SHA-256 checked at the start of each run, and the run stops on any mismatch.

| | tile | relgap |
|---|---|---|
| Winner | coarse rank 1 | coarse rank 1 |
| Precise check | ±60 m, 11 turns (−10…10°) | same |
| ±250 m re-check | always; moves only to a higher-scoring spot that passes score 0.10 + crop test | same |
| Tilt + position refinement | yes | yes |
| Height sweep | 10, 20, 30, 40, 50 °C on the winner | off |
| Refusal | tile consensus ≥ 4/9 within 2σ | (s1 − s2)/s1 ≤ 0.227 |

Changsha 240 and Rajasthan 182 / 108 (the sets of the earlier logs) are subsets of these runs. The report shows them as
their own rows.

## 1. Upload (to `/workspace/upload/`)

From `zips/` on the laptop:

| File | Size | Unpacks to `/workspace/inputs/` |
|---|---|---|
| `ideaforge_vastai_both_pipelines.zip` (unzip into `/workspace/`) | < 1 MB | code |
| `data/DATA_rajasthan_satellite_map_2tiles_0p56m_fullres_2.5GB.zip` | 2.4 GB | `rajasthan_map/` |
| `data/DATA_rajasthan_map_cache_x2x4x8.zip` | see `zip_manifest.json` | `rajasthan_map/tile_*/map_cache/` |
| `data/DATA_rajasthan_DEM_copernicus_glo30_N26_N27_E071.zip` | 81 MB | `rajasthan_dem/` |
| `data/DATA_rajasthan_290_frames_raw16bit_png.zip` | 26 MB | `rajasthan_290_frames/` |
| `data/DATA_rajasthan_210_frames_100_500m_2000plus_raw16bit_png.zip` | ~20 MB | `rajasthan_210_frames/` |
| `data/DATA_changsha_satellite_map_ref-007_0p6m.zip` | 568 MB | `changsha_map/` |
| `data/DATA_changsha_map_cache_x2x4x8.zip` | see `zip_manifest.json` | `changsha_map/map_cache/` |
| `data/DATA_changsha_360_frames_700_2000m_320x256_png.zip` | ~20 MB | `changsha_360_frames/` |

`DATA_changsha_240_frames_*.zip` is not needed: its frames are part of the 360.

## 2. Instance and setup

Use a PyTorch + CUDA 12 image (e.g. `pytorch/pytorch` with CUDA 12.x), 1 GPU, ≥ 16 GB RAM and ≥ 25 GB disk.

```bash
cd /workspace && unzip -q upload/ideaforge_vastai_both_pipelines.zip && cd ideaforge_vastai/code
bash vastai/setup.sh
```

`setup.sh` does the following:

1. Installs the requirements.
2. Checks every uploaded data zip against `vastai/zip_manifest.json` (size + SHA-256). A partial or corrupt upload stops
   it.
3. Unpacks the zips, skipping files that are already there.
4. Checks every frame, map, map cache and DEM of every dataset.
5. Runs `verify_edge` and the test suite.

## 3. Run

```bash
bash vastai/run_all.sh --only rajasthan_290:tile --n 3          # smoke test first (3 frames)
nohup bash vastai/run_all.sh > /workspace/runner_console.log 2>&1 &   # everything
tail -f /workspace/results/runner.log                           # progress
```

Other options:

- `--only changsha_360` runs both pipelines of one dataset.
- `--only rajasthan_290:relgap,rajasthan_32` picks a list.
- `--report-only` rebuilds the report and the archive.

Running the same command again resumes: finished frames are kept.

**A failing run stops the runner** with a non-zero exit. Its traceback is in `<results>/<dataset>/<pipeline>/run.log`
and in `runner.log`. The archive is refreshed before the stop. Nothing is skipped or swallowed: fix the cause and start
again.

Rough time with a GPU, from the laptop GPU logs: tile 30–40 s/frame, relgap 10–20 s/frame, so about 6–8 h for all 8
runs. Without CUDA the code still runs, on CPU, several times slower.

## 4. Logs (download `/workspace/ideaforge_results.tar.gz`, refreshed after every run)

```
results/
  runner.log                 every start / end / exit code / evaluation, with timestamps
  manifest.json              code SHA-256 per file, torch / CUDA / GPU / driver / library versions, CPU, RAM, disk,
                             per dataset: frames, heights, metadata SHA-256, map sizes, map cache manifests, DEM tiles
  pip_freeze.txt
  system/gpu.csv             nvidia-smi every 10 s: utilisation, memory, temperature, power, clocks, throttle reasons
  system/host.csv            every 10 s: load, memory, free disk, peak RSS of the runs
  REPORT.md                  per dataset: summary (incl. subsets), sigma tables, 2x2 per height, stage statistics,
                             tile vs relgap agreement
  report_summary.csv
  <dataset>/<pipeline>/
    pred.csv                 one row per frame (~75 columns): status, answer, refusal statistic, fine score, crop,
                             winner rank / source, re-check action / score / distance / near limit / crop,
                             refinement accepted / tilt change / shift / blocks, height sweep T / factor / scores,
                             tile consensus / votes, relgap, height at the answer, sigma, map levels read, timings
                             per stage, wall time, GPU peak MB, every coarse peak
    trace.jsonl              one JSON line per frame: everything above plus the metadata, settings, coarse bands /
                             window sizes, every coarse candidate with its precise check (all turn tries, ratio,
                             second peak), the winner before / after the re-check, the full re-check and refinement
                             records, the height-sweep table and every tile vote
    run.log                  console output of the run (every frame, warnings, tracebacks)
    run_info.json            command, settings, start / end, attempts, exit code, frames done, status counts
    evaluation/ evaluation.txt   scripts/evaluate.py (per frame, sigma table, summary, AUC / Youden of the statistic)
    sigma_answer_all.csv  sigma_with_rule.csv  two_by_two.csv  per_frame_evaluated.csv
```

## 5. Rebuilding the zips (laptop, CPU only)

```bash
python code/scripts/build_map_cache.py --map <map1.tif>,<map2.tif>,<changsha map>   # once per map (hashed)
python code/vastai/make_zips.py                                                      # data zips + manifest + code zip
```
