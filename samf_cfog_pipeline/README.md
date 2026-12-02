# UAV thermal geo-localisation: the current pipeline (D1 + Config A retrieval, CFOG check, block-evidence answer, no matcher)

One frame in, one answer out: a latitude and longitude, or "no match". The satellite map is searched around a start position that can be up to 5 km off. Refreshed 2026-12-02; it replaces the 2026-11-28 version (adaptive K, B's answer rules, refinement), see "What changed" below.

```
raw thermal frame + metadata (altitude above take-off, yaw/pitch/roll, camera, start position)
 -> preprocessing   Restormer -> MaDCoW (map kept, Wallis) -> ortho at the frame's ground pixel, north-up           (prep_mode "madcow"; "current" = plain ortho + stretch)
 -> retrieval       SAMF-D1 and Config A each search their own whitened tile index (9 query copies, neighbour smoothing); per-tile cosines averaged (avgraw);
                    places = tiles thinned with a 0.5 x tile minimum distance: 50 places (no cut) + 25 vote hits (tiles >= 320 m)
 -> order           a cheap CFOG pass orders the 75 candidates; the first 50 are kept
 -> check           each place: the whole frame against a map window (footprint + 0.4 x tile), headings +-12 deg x scales 0.88-1.12, steps derived per frame
 -> evidence test   5 x 5 blocks of the frame, each matched over the whole window; agree = within sigma of the whole-frame shift;
                    answer when -log10 P(luck) >= log10(50 / (1/3)) = 2.18, else next place; 8.5 s budget; else "no match"
 -> answer          the CFOG position as found (no refinement)
```

Latest numbers (T4, starts moved up to 5 km, same frames as the frozen runs): **Dahisar 500 frames 0.768** (earlier pipeline 0.825), **Pokaran 178 frames below 500 m 0.696** (earlier 0.765). The drop is the removed refinement (~0.01 Dahisar, ~0.043 Pokaran) and the answer rules that are now derived instead of tuned on Dahisar; median time fell from about 7 s to about 5 s per frame. Changsha (a third area) has not been run with this pipeline. Full tables: `RESULTS.md`. How every step works and where each constant comes from: `PIPELINE.md`. What to download, or how to make it yourself: `DRIVE_ASSETS.md`. The project's full hand-over (history, open items, plan): `docs/CONTEXT_geoloc_project.md`.

## What is in this repository
| folder / file | what |
|---|---|
| `code/samf_cfog/` | the pipeline (`pipeline/`, `prep/`, `pipelineB/`, `Ideaforge_HP/`, `tirpp/`, `tools/`), D1's code (`SAMF-work/`) |
| `scripts/final_pipeline.py` | one entry point: config, check, offset, index, whiten, run, score, table |
| `config/cfg_final.template.json` | the settings of the current pipeline written out in full (paths are placeholders; `final_pipeline.py config` writes the real file) |
| `results/` | the result tables as CSV (current pipeline and the frozen 2026-11-28 runs) |
| `notebooks/` | Colab / vast.ai notebooks: `final_pipeline_check_colab.ipynb` (the current pipeline on Pokaran and Dahisar against the frozen runs), `final_pipeline_check_vast.ipynb`, `whiten_sweep_colab.ipynb` (spectrum, whitening dimension, nms tests), `export_whitened_colab.ipynb` |
| `docs/` | `ANSWER_AND_REJECT_STRATEGY.md`: the answer / reject rule after the top 50, where each number comes from, what is a choice and what is not; `CONTEXT_geoloc_project.md`: the hand-over (task, constraints, results, open items) |
| `requirements_final.txt` | Python packages |

**Not in the repository (large or not code):** the Config A checkpoint (9.4 MB, md5 `a3d23526d9aa10d770b64cebbe7c7162`), the moved-start CSVs (they carry the ground truth; `final_pipeline.py offset` makes them from a frames CSV), the code zip the Colab notebooks expect (build it with `code/samf_cfog/tools/make_notebook.py`), the D1 checkpoint (571 MB), the Restormer weights (100 MB), the satellite maps, the raw frames, the tile indexes and the whitening files. `DRIVE_ASSETS.md` lists each with its size, where it is on the Drive, and how to rebuild it.

## Quick start A: use the prebuilt files from the Drive (fastest)
The Drive folder `newdataet1` holds the tile indexes and the cached whitening for Dahisar and Pokaran (D1 and Config A). With them nothing is embedded or learned.
```
pip install -r requirements_final.txt && pip uninstall -y torchao
python scripts/final_pipeline.py config --out cfg.json --d1-ckpt <D1 best_model.pth> --configa-ckpt <Config A checkpoint> --restormer-ckpt <restormer_thermal_merged.pth> \
        --index-d1 <D1 index folder> --index-configa <Config A index folder> [--budget 8.5]
python scripts/final_pipeline.py check --config cfg.json                  # each model must load and print OK
python scripts/final_pipeline.py run   --config cfg.json --images <frames dir> --meta <moved starts csv> --map <A.tif,B.tif> --out run1 --n 6    # smoke test
python scripts/final_pipeline.py run   --config cfg.json --images <frames dir> --meta <moved starts csv> --map <A.tif,B.tif> --out run1            # all frames
python scripts/final_pipeline.py table --run run1 --meta <moved starts csv> --map <A.tif,B.tif> --name site
```
Or open `notebooks/final_pipeline_check_colab.ipynb`, which does this against the Drive layout and compares with the frozen runs.

## Quick start B: make everything yourself (new site, new maps)
1. **Moved starts** (only for a test with known truth): `final_pipeline.py offset --meta frames.csv --out moved.csv`. In real use `lat_sc, lon_sc` is the aircraft's own position estimate.
2. **Tile index of each model** (the embeddings), around the start positions, or `--whole`: `final_pipeline.py index --config cfg.json --map A.tif,B.tif --meta moved.csv` (default `--max-size 640`; use 905 if frames need it). About 100 tiles per second per model on a T4; a 5 km circle at five sizes is about 150,000 tiles = 25 min per model. Resumable.
3. **Whitening**: `final_pipeline.py whiten --config cfg.json`. Learned from each model's own map tiles (a random 40,000 per tile size, top 1024 directions) and cached next to the index as `whiten_d1024.npz`; also learned on the first load. No frame and no truth is used.
4. Run, score, table as in A.
Tile sizes are 160 / 226 / 320 / 453 / 640 m at a step of 0.4 x size. A map set needs one index per model; the run needs the maps in the same order as the index.

## What changed since the 2026-11-28 package
| part | before | now |
|---|---|---|
| search | adaptive K (8 or 50 at gap 0.04) | 50 places, no cut; 25 vote hits; first 50 after the CFOG order |
| CFOG window / search | margin max(60 m, 0.3 x tile); scales 1.00-1.12 | margin 0.4 x tile; headings +-12 deg, scales 0.88-1.12, steps derived, climb search |
| answer | B's rules (score, lead, crop test) + early stop | block-binomial evidence test, threshold log10(N / eps) from the scoring rule |
| refinement | on (>= 300 m) | off (hand constants; cost ~0.01 / ~0.043) |
| missing tile size in one index | crash (no-match) | searched with the models that have it |
The old notebooks `embedder_full_dahisar`, `pokaran_d1_configa`, `changsha_d1_configa` (not in this package) run the **default** variant, which is no longer the frozen 2026-11-28 pipeline.

## Honest limits
- The numbers above were obtained on Dahisar and Pokaran, which were looked at while the pipeline was built (Dahisar was also the other team's development site for Config A); Changsha, never used for any choice, is the clean check and has not been run with this pipeline.
- Hand-set (not derived): the heading and scale ranges, the 5 x 5 blocks, the 0.4 margin, the pool size, the check-stage and retrieval constants; the evidence test assumes uniform random block placements for a wrong place and its null is about 4x too light in the 2-3 tail (four of the five wrong answers have sig 2.2).
- Time is the largest avoidable cause of refusals on Dahisar (43 of 95: truth in the list, not reached in 8.5 s). Not tested: a time-budget ceiling run, a Jetson run, a third site with this pipeline, the whitening policy for a new map.

## Tried after the pipeline was frozen (not adopted)
- **Block-shift position fit** (`pipeline/block_fit.py`, `block_fit_eval.py`, variant `blocks_wide_fit`, notebook `notebooks/blockfit_colab.ipynb`): a least-squares plane fit of the per-block shifts to move the answer. On Pokaran: +13 points of 1,238 (about +0.007 ps), no change in which frames were answered. Not adopted.
- **Fisher combination of the block distances** instead of the agree / not-agree tolerance (`tools/fisher_replay.py`, an offline replay): on Pokaran the decisions were identical on 177 of 178 frames (one frame answered, +3 points); right and wrong best places are far apart under both statistics there, so Pokaran cannot tell the two rules apart. Not adopted; it needs a marginal-evidence site (a Dahisar `blocks_wide_fit` run) to be tested.

## Code that was removed from this repository (2026-12-02)
Everything the current pipeline does not run was taken out, so the code reads as the pipeline: the pose refinement (`refine*`, `_refine`), the old answer rules (B's score / lead / crop-test rules, `agree`, `derived`, early stop, give-up), the adaptive-K and small-tile place counts, the five retrieval ideas (multi-scale, patch re-scoring, rotation set, hierarchical search, RRF), the DEM height option, the 5 x 5 Sobel CFOG, and the old diagnostics and generators (`rank_check`, `retrieval_tricks`, `model_shootout`, the notebook generators for them). Old config files that still carry those keys load with a note and the keys ignored (`pipeline/settings.py`, `REMOVED`). The 2026-11-28 code that had them is the frozen package of that date; it is not in this repository. `pipelineB/` is B's vendored library and still holds its own, unused, cascade and refinement code; SAMF-Swin is still selectable as an embedder (not used).

