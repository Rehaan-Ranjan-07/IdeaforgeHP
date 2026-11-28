"""Hashed map cache: pre-shrunk copies of a map, checked by SHA-256 before use (29 Nov 2026).

Build once (scripts/build_map_cache.py, CPU only):
    <map dir>/map_cache/<stem>.x2.tif, .x4.tif, .x8.tif   exact k x k area averages of the map (same dtype, rounded;
                                                           nodata pixels left out of the mean, like GDAL "average")
    <map dir>/map_cache/<stem>.cache.json                  SHA-256 + size + pixel size of the source map, the shrink
                                                           settings, CACHE_VERSION and SHA-256 + size of every copy
Use (ppt.maps.geo.open_map(paths, cache=True), scripts/run_frame.py --map-cache): verify() re-hashes the source map and
every copy and raises CacheError on any mismatch (no silent fallback to the full map); each window is then read from the
coarsest copy whose pixel x 1.25 is still <= the window's pixel (the same anti-alias rule as the full-resolution read,
ppt.maps.geo.OrthoRaster.sample_window). Results differ slightly from the full-resolution read (double averaging,
rounding to the map dtype).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

CACHE_VERSION = 1
LEVELS = (2, 4, 8)
CACHE_DIR = "map_cache"


class CacheError(RuntimeError):
    pass


def sha256(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def paths_for(map_path):
    """(cache folder, manifest json, {k: copy path}) of a map file."""
    p = Path(map_path)
    d = p.parent / CACHE_DIR
    return d, d / f"{p.stem}.cache.json", {k: d / f"{p.stem}.x{k}.tif" for k in LEVELS}


def _block_mean(a, k, nodata):
    """(bands, H, W) -> (bands, H//k, W//k) mean of each k x k cell; nodata pixels left out (all nodata -> nodata)."""
    b, h, w = a.shape
    a = a[:, :h // k * k, :w // k * k].reshape(b, h // k, k, w // k, k)
    if nodata is None:
        return a.astype(np.float64).mean(axis=(2, 4))
    ok = a != nodata
    s = np.where(ok, a, 0).astype(np.float64).sum(axis=(2, 4))
    n = ok.sum(axis=(2, 4))
    return np.where(n > 0, s / np.maximum(n, 1), float(nodata))


def build(map_path, levels=LEVELS, strip_rows=1024, log=print):
    """Write the shrunk copies and the manifest of one map file (CPU, strip by strip). Returns the manifest dict."""
    import rasterio
    from rasterio.windows import Window as RWindow
    src = Path(map_path)
    d, man_path, outs = paths_for(src)
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    big = max(levels)
    strip_rows = max(big, strip_rows // big * big)          # every strip holds whole cells of every level
    with rasterio.open(src) as ds:
        info = dict(width=ds.width, height=ds.height, count=ds.count, dtype=ds.dtypes[0], res=float(abs(ds.transform.a)),
                    nodata=ds.nodata, crs=str(ds.crs))
        dtype = np.dtype(ds.dtypes[0])
        lim = (np.iinfo(dtype).min, np.iinfo(dtype).max) if dtype.kind in "ui" else (None, None)
        dst = {}
        for k in levels:
            prof = ds.profile.copy()
            prof.update(driver="GTiff", width=ds.width // k, height=ds.height // k, transform=ds.transform * ds.transform.scale(k),
                        tiled=True, blockxsize=512, blockysize=512, compress="deflate", predictor=2, BIGTIFF="IF_SAFER")
            prof.pop("photometric", None)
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
    """Check the cache of one map file against its manifest (SHA-256 of the source map and of every copy).
    Returns [(res, path), ...] coarse to fine. Raises CacheError on anything missing or different."""
    src = Path(map_path)
    d, man_path, _ = paths_for(src)
    if not man_path.is_file():
        raise CacheError(f"no map cache for {src} (expected {man_path}); build it with scripts/build_map_cache.py")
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
    """The manifest dict of a map's cache (for run logs), or None."""
    _, man_path, _ = paths_for(map_path)
    return json.loads(man_path.read_text()) if man_path.is_file() else None
