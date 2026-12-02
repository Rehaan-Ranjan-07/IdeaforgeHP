# Low-altitude pipeline: documentation index

Team 5624. These documents cover the low-altitude pipeline (UAV altitude above take-off < 1000 m). Items marked **TO CONFIRM** in them are not closed and must not be treated as cleared.

## Documents

| File | What it is |
|---|---|
| `DECLARATIONS.md` | Public datasets, pretrained models and weights, constants fitted on development data, what is learned from the released map, packages, and what we do not do. Source for the report's data and licence section. |
| `THIRD_PARTY.txt` | Third-party components with origin and licence status; upstream licence texts are in `licenses/`. |
| `PLATFORM_DIFFERENCES.md` | The only differences between the Jetson and GPU-server runs. |
| `PREPROCESS_README.md` | What map preprocessing builds, expected runtime and size (NOT YET MEASURED), determinism. |
| `DECISIONS.md` | Where each design choice came from. |
| `README_FOR_IMAGE_BUILDER.md` | Layout, entry points and environment notes for whoever builds the container images. |
| `licenses/` | Upstream licence texts that must accompany the code (Restormer, MIT). |

## Code layout

```
code/run                  protocol loop + altitude dispatch (alt < 1000 low, alt >= 1000 high)
code/preprocess           map preprocessing driver
code/common/              config, I/O, camera, shared serving support
code/uav_prep/            UAV-image preprocessing stage
code/map_prep/            map preprocessing stage
code/retrieval/           retrieval code shared by the pipelines
code/pipelines/low_alt/   low-altitude pipeline (this documentation)
code/pipelines/high_alt/  high-altitude pipeline (later)
code/third_party/         vendored third-party code
```

Not every folder exists on every branch yet; the low-altitude work lands in stacked PRs.

## How the pieces relate

- Two preprocessing stages: **map preprocessing** (`code/preprocess`, using `code/map_prep`) sees only the reference map and runs once, offline, before any image; **UAV-image preprocessing** (`code/uav_prep`) runs per image, inside the run.
- Two pipelines selected by the `alt` column of each metadata row: `code/run` sends rows with `alt < 1000` to `pipelines.low_alt` and `alt >= 1000` to `pipelines.high_alt`. A missing or unusable `alt`, or a pipeline that is not available, gives `no_match` for that row. Nothing is carried between images.
- Both pipelines share `code/common`, `code/retrieval` and `code/third_party`, and both read the same output of map preprocessing.
- Only the low-altitude pipeline uses the code documented here for now.

## What the Jetson run needs under /data

In general terms (exact mount points are set by the organisers' harness and `code/common/config.py`):

- `code` : this repository's `code/` tree.
- `models` : weight files for the retrieval models (SAMF, Config A, DINOv2 torch hub cache), the thermal Restormer, MINIMA-ELoFTR, and an optional DEM crop of the released region. Filenames as listed in `DECLARATIONS.md` section 2.
- `preprocess` : the output of map preprocessing (map pyramid, tile embedding banks, whitening files, manifest, log). Built from the released map by `code/preprocess`; not uploaded by us.
- `map` : the released reference map (GeoTIFF scenes), read-only.

Everything except `/tmp` is read-only while serving. No network access at any time.
