"""Map preprocessing of the high-altitude pipeline, and the map / DEM readers the runner uses.
Georeferenced rasters and local N/E frames (geo.py), hashed pre-shrunk map cache (cache.py), DEM heights (dem.py),
DEM height gate (dem_gate.py). Ported from code_v7_fast/code/ppt/maps/.
prepare.py (new, from v7 scripts/prepare_map.py + build_map_cache.py): /data/map -> /data/preprocess/high_alt/ (base copies,
hashed cache under a cache root, manifest.json); code/preprocess runs it, serve calls prepare.ensure_prepared().

Version 7.0.0 (2026-12-04). Target: Python 3.10, numpy 1.26.4, rasterio 1.4.4, pyproj 3.7.1.
FORMAT_VERSION: format of what map preprocessing writes to /data/preprocess. Bump it whenever that output changes;
serve refuses preprocess output with another FORMAT_VERSION.
"""
__version__ = "7.0.0"
FORMAT_VERSION = 1
