# samf_cfog v3: SAMF finds the places, B's CFOG check decides (no matcher)

```
raw UAV frame + metadata
 → prep/        B's geometry, nothing learned: lens model, raw yaw/pitch/roll, height = raw altitude (v3: no DEM),
                ONE flattening at the frame's own ground pixel (h / fx), north-up; largest tile size whose square is
                ≥ 80 % real ground → 252 px query
 → SAMF-D1      9 query copies (heading −3/0/+3° × size 1.00/1.05/1.10), cosine in a WHITENED 1024-d space (PCA learned
                from the map's tiles), neighbour smoothing, top 25 + A's multi-crop vote (≥ 320 m tiles) → ~25–50 places
 → order        A's cheap CFOG pass orders the places (drops none); places < 0.25 × tile size apart merged
 → check        every place: the WHOLE flattened frame vs a map window at the frame's own ground pixel; B's match_dense:
                headings −12…12° (1.5° steps, coarse-to-fine) × sizes 1.00/1.04/1.08/1.12;
                early stop (best ≥ 0.15, lead ≥ 0.03, ≥ 4 checks); no new check after 8.5 s
 → answer       B's 5 km rules: score ≥ 0.10; 4-part crop test; lead over distant rivals ≥ 0.03 (≥ 0.01 if score ≥ 0.15)
                else "no match"
```

See `../PIPELINE_REPORT.md` (what the pipeline does, settings, how to run) and `../TESTS_REPORT.md` (every experiment
and result). Everything runs on Colab (T4); the laptop only does quick smoke tests.

| file | what |
|---|---|
| `pipeline/locate.py` | the method (Locator): search, vote, order, check, answer |
| `pipeline/settings.py` | every number above (PipeConfig; override with a JSON `--config`) |
| `pipeline/final.py` | run over frames, one line per frame to `predictions.csv` (+ `candidates.jsonl`), resumes |
| `pipeline/score.py` | PS score, recall per step, time per step, by altitude (truth read only here) |
| `pipeline/make_offset.py` | moved start positions (up to 5 km, seeded) |
| `pipeline/build_index.py`, `embedder.py` | SAMF-D1 tile index / embedder |
| `prep/` | preprocessing (flattening, tiles, map overviews) |
| `pipelineB/ppt/` | B's code: flattening, CFOG, match_dense, crop test |
| `Ideaforge_HP/.../geoloc/` | A's code: multi-crop vote, cheap CFOG (ordering only) |
| `tools/make_*.py` | write the Colab notebooks and `samf_cfog_code.zip` |

v3 = v2 + raw altitude (no DEM, no per-place height scale) + 8.5 s time budget. The DEM code is still there
(`use_dem=True`, `cand_height=True`, `pipelineB/scripts/fetch_dem.py`). Experiment switches that are off in v3:
`k_sq_small`, `max_checks_small` (more places for 160 / 226 m tiles) and `give_up`.
