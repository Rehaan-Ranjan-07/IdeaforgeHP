"""Build and verify the hashed map cache: pre-shrunk copies of a map, checked by SHA-256 before use.

Cache folder: <map dir>/map_cache/ (default) or the root set by set_cache_root() (one flat folder for all maps; two maps
with the same name raise CacheError). <name> is the map file's stem, or under a root the name set_cache_root() was given for
it (prepare.cache_name: unique even when files in different sub-folders share a file name). The cache is built once, on
the CPU, by prepare.py:
    <name>.x2.tif ... .x16.tif        (k = LEVELS = 2, 4, 8, 10, 12, 14, 16) exact k x k area averages (same dtype, rounded, no-data left out of the mean, as GDAL "average")
    <name>.cache.json                 SHA-256 + size + pixel size of the source, shrink settings, CACHE_VERSION, SHA-256 + size of each copy
Use (geo.open_map(paths, cache=True)): verify() re-hashes the source and the copies and raises CacheError on any mismatch
(no silent fallback); each window is read from the coarsest copy whose pixel x 1.25 is still <= the window's pixel (the
same anti-alias rule as geo.OrthoRaster.sample_window). Results differ slightly from a full-resolution read (double
averaging, dtype rounding). The copies are written uncompressed (a window read skips the deflate decode; the files are
~1.3-1.5x larger than with deflate).
Levels x10 / x12 / x14 / x16 (5.6 / 6.7 / 7.8 / 9.0 m at 0.56 m) cover the map windows of flights up to 3000 m, as
code_v11_prepalt_maplevels. verify() refuses a cache of another CACHE_VERSION: rebuild it with code/preprocess.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

CACHE_VERSION = 2          # 8.0.0: levels below; a version 1 cache (x2/x4/x8) is refused by verify() and must be rebuilt
LEVELS = (2, 4, 8, 10, 12, 14, 16)
CACHE_DIR = "map_cache"
COPY_COMPRESS = None        # 7.2.0: uncompressed copies (None); "deflate" = the v7 / 7.0.0 files


class CacheError(RuntimeError):
    """Raised when a map cache is missing, stale or inconsistent with its manifest."""
    pass


def sha256(path, chunk=1 << 22) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


_CACHE_ROOT = None      # None: <map dir>/map_cache/
_ROOT_STEMS = {}        # name -> map file while a root is set (maps with the same name would share files)
_ROOT_NAMES = {}        # map file -> name of its cache files under the root; a file not listed uses its stem


def _key(path) -> str:
    return os.path.normcase(os.path.realpath(path))


def set_cache_root(path_or_none, names=None):
    """Keep every map's cache in one folder (for a read-only map dir); None restores <map dir>/map_cache/. Process-wide.

    names: {map file: name of its cache files} under this root (prepare.cache_name, as the preprocessing named them);
    a map not listed uses its stem.
    """
    global _CACHE_ROOT
    _CACHE_ROOT = None if path_or_none is None else Path(path_or_none)
    _ROOT_STEMS.clear()
    _ROOT_NAMES.clear()
    if _CACHE_ROOT is not None and names:
        _ROOT_NAMES.update({_key(p): str(n) for p, n in names.items()})


def get_cache_root():
    """Return the root set by set_cache_root(), or None."""
    return _CACHE_ROOT


def paths_for(map_path):
    """Return (cache folder, manifest json, {k: copy path}) of a map file.

    Raises CacheError if another map with the same name already uses the cache root.
    """
    p = Path(map_path)
    name = p.stem
    if _CACHE_ROOT is None:
        d = p.parent / CACHE_DIR
    else:
        d = _CACHE_ROOT
        key = _key(p)
        name = _ROOT_NAMES.get(key, name)
        other = _ROOT_STEMS.setdefault(name, key)
        if other != key:
            raise CacheError(f"two map files share the cache name {name!r} ({other} and {p}): their caches would share "
                             f"the files {name}.x2 ... .x16.tif in {d}; rename one of them")
    return d, d / f"{name}.cache.json", {k: d / f"{name}.x{k}.tif" for k in LEVELS}


def _block_mean(a, k, nodata):
    """Return the mean of each k x k cell, (bands, H, W) -> (bands, H//k, W//k); no-data excluded (all no-data -> nodata)."""
    b, h, w = a.shape
    a = a[:, :h // k * k, :w // k * k].reshape(b, h // k, k, w // k, k)
    if nodata is None:
        return a.astype(np.float64).mean(axis=(2, 4))
    ok = a != nodata
    s = np.where(ok, a, 0).astype(np.float64).sum(axis=(2, 4))
    n = ok.sum(axis=(2, 4))
    return np.where(n > 0, s / np.maximum(n, 1), float(nodata))


def build(map_path, levels=LEVELS, strip_rows=1024, log=print):
    """Write the shrunk copies and the manifest of one map file, strip by strip, and return the manifest."""
    import rasterio
    from rasterio.windows import Window as RWindow
    from high_alt.map_prep.geo import pixel_size_m   # metres, correct for lat/lon maps
    src = Path(map_path)
    d, man_path, outs = paths_for(src)
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cell = math.lcm(*levels)                                # 1680 for 2..16: a multiple of every level, not only the largest
    strip_rows = max(cell, strip_rows // cell * cell)       # every strip holds whole cells of every level
    with rasterio.open(src) as ds:
        info = dict(width=ds.width, height=ds.height, count=ds.count, dtype=ds.dtypes[0], res=pixel_size_m(ds),
                    nodata=ds.nodata, crs=str(ds.crs))
        dtype = np.dtype(ds.dtypes[0])
        lim = (np.iinfo(dtype).min, np.iinfo(dtype).max) if dtype.kind in "ui" else (None, None)
        dst = {}
        for k in levels:
            prof = ds.profile.copy()
            prof.update(driver="GTiff", width=ds.width // k, height=ds.height // k, transform=ds.transform * ds.transform.scale(k),
                        tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
            for key in ("compress", "predictor", "photometric"):
                prof.pop(key, None)
            if COPY_COMPRESS:
                prof.update(compress=COPY_COMPRESS, predictor=2)
            dst[k] = rasterio.open(outs[k], "w", **prof)
            dst[k].colorinterp = ds.colorinterp
        for r0 in range(0, ds.height, strip_rows):
            nrows = min(strip_rows, ds.height - r0)
            a = ds.read(window=RWindow(0, r0, ds.width, nrows))
            for k in levels:
                m = _block_mean(a, k, ds.nodata)
                if m.shape[1] == 0:
                    continue
                m = np.rint(m)
                if lim[0] is not None:
                    m = np.clip(m, *lim)
                dst[k].write(m.astype(dtype), window=RWindow(0, r0 // k, m.shape[2], m.shape[1]))
            log(f"  {src.name}: rows {r0 + nrows}/{ds.height} ({time.perf_counter() - t0:.0f} s)")
        for f in dst.values():
            f.close()
    man = dict(cache_version=CACHE_VERSION, created=time.strftime("%Y-%m-%dT%H:%M:%S"), method="exact k x k mean, "
               "nodata left out, rounded to the map dtype", source=dict(name=src.name, bytes=src.stat().st_size,
                                                                       sha256=sha256(src), **info),
               levels={str(k): dict(file=outs[k].name, factor=k, res=info["res"] * k, bytes=outs[k].stat().st_size,
                                    sha256=sha256(outs[k])) for k in levels})
    man_path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    log(f"  wrote {man_path} ({time.perf_counter() - t0:.0f} s)")
    return man


def verify(map_path, log=print):
    """Check a map's cache against its manifest and return [(res, path), ...], coarse to fine.

    Raises CacheError on any mismatch.
    """
    src = Path(map_path)
    d, man_path, _ = paths_for(src)
    if not man_path.is_file():
        raise CacheError(f"no map cache for {src} (expected {man_path}); build it with high_alt.map_prep.prepare "
                         "(code/preprocess)")
    man = json.loads(man_path.read_text())
    if man.get("cache_version") != CACHE_VERSION:
        raise CacheError(f"{man_path}: cache version {man.get('cache_version')} != {CACHE_VERSION}; rebuild it")
    s = man["source"]
    if src.stat().st_size != s["bytes"] or sha256(src) != s["sha256"]:
        raise CacheError(f"{man_path}: built from a different map than {src} (size / SHA-256 differ); rebuild it")
    out = []
    for k, lv in man["levels"].items():
        p = d / lv["file"]
        if not p.is_file() or p.stat().st_size != lv["bytes"] or sha256(p) != lv["sha256"]:
            raise CacheError(f"{p}: missing or different from {man_path} (size / SHA-256); rebuild the cache")
        out.append((float(lv["res"]), str(p)))
    log(f"map cache OK: {src.name} -> " + ", ".join(f"{Path(p).name} ({r:.2f} m)" for r, p in out) +
        f" [source sha256 {s['sha256'][:12]}]")
    return sorted(out, reverse=True)


def manifest(map_path):
    """Return the map's cache manifest (for run logs), or None."""
    _, man_path, _ = paths_for(map_path)
    return json.loads(man_path.read_text()) if man_path.is_file() else None
