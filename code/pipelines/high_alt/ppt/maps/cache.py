"""Hashed map cache: the module is the map preparation's (map_prep/highalt_map_cache.py), which builds the copies and which this reader verifies them with.
It is one file, so the builder and the reader cannot drift; the copies live under /data/preprocess/highalt/map_cache/."""
from map_prep.highalt_map_cache import (CACHE_DIR, CACHE_VERSION, LEVELS, CacheError, _block_mean, build, cache_stem,  # noqa: F401
                                        default_dir, manifest, paths_for, sha256, verify)

__all__ = ["CACHE_DIR", "CACHE_VERSION", "LEVELS", "CacheError", "build", "cache_stem", "default_dir", "manifest", "paths_for", "sha256", "verify"]
