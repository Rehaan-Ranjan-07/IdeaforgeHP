# PREPROCESS_README.md (map preprocessing, low-altitude pipeline)

`code/preprocess` (no arguments, offline, deterministic) is the map preprocessing driver. It reads only the map, the code and the models; writes only the preprocessing output folder;
log at `preprocess.log` in that folder. It sees the MAP only: no test frame exists at that point. (At run time the folders are `/data/map`, `/data/code`, `/data/models`, `/data/preprocess`.)

## What it builds
| Output | What | Step (validated code, settings unchanged) |
|---|---|---|
| `pyramid/*.tif` | shrunk copies of the map, x2 (0.56 m) ... x64 | pyramid step in `code/map_prep/` |
| `samf/tiles/L*.npz` | the whole map cut into square tiles at 10 sizes (160 m ... 3.6 km, step 0.4 x size), each embedded with SAMF (8192-d, fp16) | tiling step in `code/map_prep/`, whole-map mode |
| `cfga/tiles/L*.npz` | the same tiles embedded with Config A (2304-d, fp16) | the same, with Config A swapped in |
| `whiten/*.npz` | PCA whitening (1024 directions) learned from those two banks, per level; a level with fewer than 3000 tiles stays unwhitened | whitening step in `code/map_prep/` |
| `map_manifest.json`, `preprocess.log` | what was built, sizes, seconds | `code/preprocess` |

This is the training-on-the-map step the organisers allow: PCA whitening is the only thing learned from the map. No network, no manual step.

## Expected run time and output size
NOT YET MEASURED for the whole-map mode. What we have, measured on the development laptop (RTX 4050 6 GB), newD1 map (41.6 GB, four scenes):
* the previous (frame-pruned) preparation of the newD1 banks plus queries and whitening took about 2.4 h elapsed;
* its output was 8.8 GB: pyramid 5.8 GB, SAMF tiles 2.2 GB, Config A tiles 0.6 GB, whitening 0.24 GB.
Whole-map output will be larger than the pruned one by the ratio of map area to the area around the frames. TO DO: run `code/preprocess` on the newD1 map and write both numbers here, then again on the organisers' server specification once published (4 December).

## Determinism
Fixed seeds (whitening seed 0), sorted scan order, no network. GPU float arithmetic can differ in the last digits between GPUs; the banks of the Jetson run are the ones the organisers' server builds, exactly the situation we are scored in.
