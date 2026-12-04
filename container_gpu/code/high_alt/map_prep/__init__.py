"""Map preprocessing and the map / DEM readers: geo.py (rasters, local N/E frames), cache.py (hashed pre-shrunk map cache),
dem.py, dem_gate.py, prepare.py (/data/map -> /data/preprocess/high_alt/; serve calls prepare.ensure_prepared()).

FORMAT_VERSION is the on-disk format under /data/preprocess; bump it whenever that output changes (serve refuses a mismatch).
"""
__version__ = "7.0.0"
FORMAT_VERSION = 1
