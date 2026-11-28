# Run logs (relgap pipeline)

Every folder is one run with the refusal rule relgap ≤ 0.227. `pred.csv` holds one row per frame, and the would-be
answer of refused frames is in `lat_answer` / `lon_answer`. Evaluate any run with:

```bash
cd code && python scripts/evaluate.py --pred ../run_logs/<run>/pred.csv --meta ../data/test_sets/<set>.csv --reject relgap
```

| Folder | Date | Test set (`data/test_sets/`) | Settings at the time | Result |
|---|---|---|---|---|
| `rajasthan_182_this_folder/` | 25–27 Nov 2026 | `rajasthan_182_frames_800_2000m.csv` | sobel5, top-4 precise check, winner by coarse score among those passing score bar + crop test, ±250 m re-check (margin 0.03), DEM, no height sweep | 0.404 → **0.536**, 0 wrong answered, 59 refused (`evaluation/`, `sigma_table.md`, `sigma_comparison.*`) |
| `rajasthan_108_500_800_this_folder/` | 26–27 Nov 2026 | `rajasthan_108_frames_500_800m.csv` | same | 0.753, 4 wrong answered, 0 refused |
| `changsha_360_sobel5_top4_relgap/` | 27–28 Nov 2026 | `changsha_360_disc5km.csv` | same, no DEM | −0.006 → **0.377**, 38 wrong answered, 103 refused (`evaluation_0.227/`) |
| `2026-11-28_cpu_smoke_current_relgap/` | 28 Nov 2026 | `smoke_10_frames.csv` (first frame) | **current code**: sobel3, rank-1 winner, ±60 m / 11 turns, ±250 m re-check without margin, refinement, no sweep; CPU only | see below |

## Sub-analyses of the Changsha run

- `evaluation_0.227/`: `evaluate.py` output (per frame, sigma table, summary, AUC 0.895, Youden J).
- `relgap_0.197/`: the same run scored with threshold 0.197.
- `excluding_900m/`: tables without the 900 m flight, and without the night flight.
- `excluding_city5_night/`: tables without the city-5 night flight.
- `frames_900m/`: contact sheets of the 900 m frames.

## `2026-11-28_cpu_smoke_current_relgap/`

The same frame (Rajasthan, 1173 m) through the current code, run on CPU:

| File | Map reading | Frame time | Answer |
|---|---|---|---|
| `cpu_relgap.csv` / `.jsonl` | full resolution | 27.9 s | within 1σ |
| `cache_relgap.csv` / `.jsonl` + `cache_relgap_console.log` | hashed map cache, 4.48 m copy | 18.8 s | within 1σ; moved 0.85 m vs full read |
| `build_map_cache.log` | building + verifying the three map caches (CPU) | | |

The `.jsonl` files show the per-frame trace format: the coarse peaks, the precise check with every turn try, the
re-check, the refinement (21 blocks, 0.30° tilt change) and the timings.
