# tools/map_preprocessing

Host-side tool from `final_highalt/map_preprocessing/map_preprocessing_v11` (2026-12-05), adapted to this container. It does
two things before a run, and nothing else:

1. **DEM**: works out the Copernicus GLO-30 1 deg tiles that cover the map(s) from the GeoTIFF's own coordinates (any CRS) and
   downloads them from the public AWS bucket (no login) into `container_jetson/models/dem/` (the default `--dem-dir`). That
   is the folder `runner/serve.py find_dem` reads (`/data/models/dem`); without it serve runs without the DEM gate. The
   evaluation is offline, so run this before the freeze.
2. **Map cache**: the pipeline's own cache (`high_alt.map_prep.cache`: x2..x16, uncompressed, SHA-256 manifest, cache
   version 2) in `<map folder>/map_cache/`. A map finer than 0.56 m (Cartosat-3 0.28 m) is first averaged down with
   `high_alt.map_prep.prepare.base_copy` into `<map folder>/ppt_derived/`. For host-side checks and x86 runs against
   the map folder. In the container, `code/preprocess` builds the cache that serve actually loads (under
   `/data/preprocess/high_alt/`). It skips `map_cache/` and `ppt_derived/` when it looks for maps.

```
python3.10 -m venv .venv && .venv/bin/pip install -r tools/map_preprocessing/requirements.txt
.venv/bin/python tools/map_preprocessing/preprocess_map.py --map /path/map1.tif,/path/map2.tif   # both steps
.venv/bin/python tools/map_preprocessing/preprocess_map.py --map /path/map.tif --no-cache        # DEM only
```
Maps may also be `.zip` files holding GeoTIFFs. Other flags: `--dem-dir`, `--base-res` (0 = keep the map's pixel),
`--work-dir` (where zips are unzipped), `--no-dem`, and `--summary` (default `./map_preprocessing_summary.json`;
keep it out of `code/` and `models/`, which are frozen).

Behaviour (as v11): both steps run at once, and a failure in one never stops the other. Re-running continues: valid DEM
tiles and valid caches are kept, and an invalid, half-written or other-version cache is rebuilt. Sea tiles (HTTP 403/404)
are skipped. Downloads retry 5 times. Free disk space is checked before writing. Errors are printed as readable messages,
not tracebacks. The exit code is 0 only if every requested step completed. The map path is used as given (symlinks are
not followed), and the cache is written next to it.

## Changes from v11
- **Cache**: v11's `map_cache.py` writes cache version 2 (x2..x16, for `code_v10/v11_maplevels`). This pipeline
  (`map_prep/cache.py`, `CACHE_VERSION = 2` since high_alt 9.1.0, the same levels x2..x16) writes the same
  levels; the tool imports the pipeline's `high_alt.map_prep.cache` from `../../code`. v11's `map_cache.py` is not shipped.
- **Base copy**: v11's own copy of the averaging is replaced by `prepare.base_copy`. Same k x k area average, but the
  pixel size comes from `geo.pixel_size_m`, which is in metres for lat/lon maps too; v11 used `abs(transform.a)`. It is
  written to `.part.tif` and renamed at the end.
- **Defaults**: `--dem-dir` defaults to `models/dem`, and the summary is written to `--summary`, not next to the DEM folder.
  Added `--no-cache` and `--no-dem`.
- **Library versions**: the image's own (`requirements.txt`: Python 3.10, numpy 1.26.4, opencv-contrib-python-headless
  4.10.0.84, rasterio 1.4.4, pyproj 3.7.1), not v11's `numpy>=2.0` / `opencv-python>=4.9`. v11's code uses no numpy 2 API.

The DEM is the Copernicus DEM GLO-30 (public dataset): declare it in the report and in `freeze.py --public-datasets`.
