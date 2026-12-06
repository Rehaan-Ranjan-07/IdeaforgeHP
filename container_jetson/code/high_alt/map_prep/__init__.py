"""Map preprocessing and the map / DEM readers: geo.py (rasters, local N/E frames), cache.py (hashed pre-shrunk map cache),
dem.py, dem_gate.py, coarse_feat.py (7.2.0: precomputed coarse CFOG features, opt-in at serve), prepare.py (/data/map -> /data/preprocess/high_alt/; serve calls prepare.ensure_prepared()).

FORMAT_VERSION is the on-disk format under /data/preprocess; bump it whenever that output changes (serve refuses a mismatch).
"""
__version__ = "8.0.0"
FORMAT_VERSION = 3          # 3 (8.0.0): map cache x2..x16 (CACHE_VERSION 2)
# 2          # 2 (7.2.0): coarse_feat/ + manifest key coarse_feat; uncompressed cached copies
