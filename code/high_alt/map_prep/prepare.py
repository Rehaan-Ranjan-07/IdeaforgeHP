"""Map preprocessing of the high-altitude pipeline: /data/map -> /data/preprocess/high_alt/, once per map.

Version 7.0.0 (2026-12-04). Target: Python 3.10, numpy 1.26.4, OpenCV 4.10.0.84, rasterio 1.4.4.
Merges code_v7_fast/code/scripts/prepare_map.py (base copy) and scripts/build_map_cache.py (hashed map cache) and
v7 run.py's map search; numbers unchanged. Copies are byte-identical to v7's for the same map.

For every map GeoTIFF in map_dir (*.tif / *.tiff in any sub-folder, sorted by path, as v7 run.py; `map_cache/` and
`ppt_derived/` folders are skipped, and so are files that rasterio cannot open or that have no CRS, with a warning):
  1. base copy: a map finer than base_res (default 0.56 m; final map Cartosat-3 PAN 0.28 m) is averaged down to it ->
     <out>/high_alt/maps/<stem>.base.tif (k = round(base_res / pixel) x k plain mean, uint16, as v7 prepare_map.py).
     Coarser maps are used as they are, from map_dir.
  2. hashed map cache of the map to open: <out>/high_alt/map_cache/<stem>.x2/.x4/.x8.tif + <stem>.cache.json (cache.py,
     cache root = that folder), then verified (as v7 build_map_cache.py).
  3. <out>/high_alt/manifest.json (written last; a run that fails leaves none): format_version, component versions,
     source maps (relative path, size, SHA-256), the maps to open and the cache root as paths RELATIVE to
     {"base": "preprocess" | "map"} (so the output works when preprocess ran on another machine with the same /data
     layout), base_res, timings.

Public API (runner/serve.py calls these):
  run(map_dir, out_dir, log) -> manifest dict                 code/preprocess calls run("/data/map", "/data/preprocess")
  load_manifest(preprocess_dir, map_dir) -> {"maps": [abs paths], "cache_root": abs path, "versions", "manifest"}
  ensure_prepared(map_dir, preprocess_dir, scratch_dir, log) -> same as load_manifest; falls back to a fresh run()
      into scratch_dir (never writes into preprocess_dir or map_dir) and leaves cache.set_cache_root(result["cache_root"])
      set, so that geo.open_map(result["maps"], cache=True) works.
"""
from __future__ import annotations

import importlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from high_alt import map_prep
from high_alt.map_prep import cache

MAP_EXT = {".tif", ".tiff"}                    # v7 run.py
SKIP_DIRS = {cache.CACHE_DIR, "ppt_derived"}   # v7 cache / v7 prepare_map.py output folders, never maps
BASE_RES = 0.56                                # v7 prepare_map.py --base-res default
SUBDIR = "high_alt"                            # everything of this pipeline under <preprocess dir>/high_alt/
MAPS_SUBDIR = "maps"
CACHE_SUBDIR = "map_cache"
MANIFEST = "manifest.json"


# ----------------------------------------------------------------------------------------------- map search
def find_maps(map_dir, log=print):
    """Map GeoTIFFs in map_dir (any sub-folder, symlinks followed), sorted by path as v7 run.py find_maps. Files that
    rasterio cannot open or without a CRS are skipped with a warning. Raises RuntimeError when none is left."""
    import rasterio
    map_dir = Path(map_dir)
    if not map_dir.is_dir():
        raise RuntimeError(f"map folder not found: {map_dir}")
    cands = []
    for root, dirs, files in os.walk(map_dir, followlinks=True):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        cands += [Path(root) / f for f in files if Path(f).suffix.lower() in MAP_EXT]
    maps = []
    for p in sorted(cands):
        try:
            with rasterio.open(p) as ds:
                ok = ds.crs is not None
        except Exception as e:  # noqa: BLE001 (any GDAL failure: not a map)
            log(f"WARNING: {p}: not readable as a GeoTIFF ({e}); skipped")
            continue
        if not ok:
            log(f"WARNING: {p}: no CRS (not a georeferenced map); skipped")
            continue
        maps.append(p)
    if not maps:
        raise RuntimeError(f"no map GeoTIFF (*.tif, *.tiff with a CRS) found in {map_dir}")
    return maps


def _rel(path, base) -> str:
    return Path(path).relative_to(base).as_posix()


# ----------------------------------------------------------------------------------------------- base copy
def base_factor(path, base_res=BASE_RES) -> int:
    """k of the base copy (v7 prepare_map.base_copy): round(base_res / pixel size); k < 2 -> the map is used as it is."""
    import rasterio
    if not base_res or base_res <= 0:
        return 1
    from high_alt.map_prep.geo import pixel_size_m
    with rasterio.open(path) as ds:
        return int(round(base_res / pixel_size_m(ds)))   # metres (v7: abs(transform.a))


def base_copy(path, out, base_res=BASE_RES, strip=1024, log=print):
    """v7 scripts/prepare_map.py base_copy, written to `out` (always rebuilt; v7 reused a copy newer than the map):
    a map finer than base_res -> k x k plain average (k = round(base_res / pixel size)), gray from the visible bands,
    uint16, nodata 0, deflate, 512 px tiles, no overviews. Returns the file to use (the original if it is not finer)."""
    import rasterio
    from rasterio.windows import Window as RWindow
    from high_alt.map_prep.geo import visible_bands
    path, out = Path(path), Path(out)
    from high_alt.map_prep.geo import pixel_size_m
    with rasterio.open(path) as ds:
        res = pixel_size_m(ds)                           # metres (v7: abs(transform.a))
        k = int(round(base_res / res))
        if k < 2:
            return str(path)
        bands = visible_bands(ds)
        out.parent.mkdir(parents=True, exist_ok=True)
        W, H = ds.width // k, ds.height // k
        prof = dict(driver="GTiff", width=W, height=H, count=1, dtype="uint16", crs=ds.crs,
                    transform=ds.transform * ds.transform.scale(k, k), nodata=0, tiled=True, blockxsize=512,
                    blockysize=512, compress="deflate", predictor=2, BIGTIFF="IF_SAFER")
        t = time.perf_counter()
        rows = max(k, (strip // k) * k)
        with rasterio.open(out, "w", **prof) as dst:
            for r0 in range(0, H * k, rows):
                nr = min(rows, H * k - r0)
                data = ds.read(bands, window=RWindow(0, r0, W * k, nr)).astype(np.float32)
                img = (cv2.cvtColor(np.ascontiguousarray(np.moveaxis(data[:3], 0, -1)), cv2.COLOR_RGB2GRAY)
                       if len(bands) >= 3 else data[0])
                small = img.reshape(nr // k, k, W, k).mean(axis=(1, 3))       # area average, as prep_cartosat
                dst.write(np.clip(small, 0, 65535).astype(np.uint16), 1, window=RWindow(0, r0 // k, W, nr // k))
        log(f"  {path.name}: {res:.2f} m -> {out.name} {res * k:.2f} m ({W}x{H} px, "
            f"{out.stat().st_size / 1e6:.0f} MB, {time.perf_counter() - t:.0f} s)")
    return str(out)


# ----------------------------------------------------------------------------------------------- versions
def _versions():
    """(high_alt.versions(), None), or what can be read per component and the error when that call fails."""
    try:
        import high_alt
        return high_alt.versions(), None
    except Exception as e:  # noqa: BLE001 (a component that does not import must not stop the preprocessing)
        err = f"high_alt.versions() failed: {type(e).__name__}: {e}"
    out = {}
    for name in ("high_alt", "high_alt.common", "high_alt.map_prep", "high_alt.image_proc", "high_alt.runner"):
        key = "high_alt" if name == "high_alt" else name.split(".", 1)[1]
        try:
            out[key] = getattr(importlib.import_module(name), "__version__", "no __version__")
        except Exception as e:  # noqa: BLE001
            out[key] = f"import failed: {type(e).__name__}: {e}"
    out["map_prep.FORMAT_VERSION"] = map_prep.FORMAT_VERSION
    return out, err


# ----------------------------------------------------------------------------------------------- run
def run(map_dir="/data/map", out_dir="/data/preprocess", log=print, base_res=BASE_RES) -> dict:
    """Prepare every map in map_dir into <out_dir>/high_alt/ (base copies in maps/, hashed cache in map_cache/,
    manifest.json last). Returns the manifest dict. Raises RuntimeError (or cache.CacheError) on failure."""
    t_all = time.perf_counter()
    map_dir, out_dir = Path(map_dir), Path(out_dir)
    root = out_dir / SUBDIR
    man_path = root / MANIFEST
    root.mkdir(parents=True, exist_ok=True)
    if man_path.exists():
        man_path.unlink()                                   # a run that fails below leaves no valid manifest
    versions, versions_error = _versions()
    if versions_error:
        log(f"WARNING: {versions_error}; recording the component versions that import")
    log(f"high_alt map preprocessing {map_prep.__version__} (FORMAT_VERSION {map_prep.FORMAT_VERSION}): "
        f"{map_dir} -> {root}, base resolution {base_res} m")

    # plan first (nothing written yet): which map is base-copied, and the file name every map's cache will use
    maps = find_maps(map_dir, log)
    plan = []
    for p in maps:
        k = base_factor(p, base_res)
        use = root / MAPS_SUBDIR / f"{p.stem}.base.tif" if k >= 2 else p
        plan.append((p, k, use))
    stems = {}
    for p, _k, use in plan:
        if use.stem in stems:
            raise RuntimeError(f"two maps would share the cache / base-copy name {use.stem!r}: {stems[use.stem]} and "
                               f"{p}; rename one of them")
        stems[use.stem] = p
    log(f"{len(maps)} map file(s): " + ", ".join(f"{_rel(p, map_dir)} ({'base copy x' + str(k) if k >= 2 else 'as is'})"
                                                  for p, k, _ in plan))

    cache_dir = root / CACHE_SUBDIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    prev_root = cache.get_cache_root()
    cache.set_cache_root(cache_dir)
    sources, to_open, timings = [], [], {}
    try:
        for p, k, use in plan:
            rel = _rel(p, map_dir)
            tm = timings[rel] = {}
            t = time.perf_counter()
            sources.append(dict(path=rel, bytes=p.stat().st_size, sha256=cache.sha256(p)))
            tm["hash_s"] = round(time.perf_counter() - t, 2)
            if k >= 2:
                t = time.perf_counter()
                got = Path(base_copy(p, use, base_res, log=log))
                assert got == use, (got, use)
                tm["base_copy_s"] = round(time.perf_counter() - t, 2)
                to_open.append(dict(base="preprocess", path=_rel(use, out_dir), source=rel, base_factor=k))
            else:
                to_open.append(dict(base="map", path=rel, source=rel, base_factor=1))
            t = time.perf_counter()
            log(f"building map cache of {use.name} (levels {cache.LEVELS}) ...")
            cache.build(use, log=log)
            tm["cache_s"] = round(time.perf_counter() - t, 2)
            t = time.perf_counter()
            cache.verify(use, log=log)
            tm["verify_s"] = round(time.perf_counter() - t, 2)
    finally:
        cache.set_cache_root(prev_root)

    timings["total_s"] = round(time.perf_counter() - t_all, 2)
    man = dict(format_version=map_prep.FORMAT_VERSION, created=time.strftime("%Y-%m-%dT%H:%M:%S"),
               versions=versions, versions_error=versions_error,
               host=dict(machine=platform.machine(), python=platform.python_version(), numpy=np.__version__,
                         opencv=cv2.__version__, rasterio=_mod_version("rasterio")),
               base_res=base_res, cache_version=cache.CACHE_VERSION, cache_levels=list(cache.LEVELS),
               sources=sources, maps=to_open, cache_root=dict(base="preprocess", path=_rel(cache_dir, out_dir)),
               timings=timings)
    tmp = man_path.with_name(MANIFEST + ".tmp")
    tmp.write_text(json.dumps(man, indent=1), encoding="utf-8")
    os.replace(tmp, man_path)
    log(f"wrote {man_path} ({len(to_open)} map(s), {timings['total_s']:.0f} s)")
    return man


def _mod_version(name):
    try:
        return importlib.import_module(name).__version__
    except Exception:  # noqa: BLE001
        return None


# ----------------------------------------------------------------------------------------------- load / ensure
def _resolve(entry, preprocess_dir, map_dir, what):
    bases = {"preprocess": Path(preprocess_dir), "map": Path(map_dir)}
    if not isinstance(entry, dict) or entry.get("base") not in bases or not isinstance(entry.get("path"), str):
        raise RuntimeError(f"preprocess manifest: bad {what} entry {entry!r} (expected {{'base': 'preprocess' | "
                           "'map', 'path': relative path}})")
    rel = Path(entry["path"])
    if rel.is_absolute() or ".." in rel.parts:
        raise RuntimeError(f"preprocess manifest: {what} path {entry['path']!r} is not a relative path inside "
                           f"the {entry['base']} folder")
    return bases[entry["base"]] / rel


def load_manifest(preprocess_dir="/data/preprocess", map_dir="/data/map") -> dict:
    """Read and check <preprocess_dir>/high_alt/manifest.json. Returns {"maps": [absolute paths of the maps to open, in
    order], "cache_root": absolute path for cache.set_cache_root, "versions": versions at preprocess time, "manifest":
    the raw dict}. Raises RuntimeError when it is missing, unreadable, of another FORMAT_VERSION, or names a missing
    file. Does not hash anything (cache.verify / geo.open_map(paths, cache=True) do)."""
    man_path = Path(preprocess_dir) / SUBDIR / MANIFEST
    if not man_path.is_file():
        raise RuntimeError(f"no high_alt preprocess manifest at {man_path}: run code/preprocess "
                           "(high_alt.map_prep.prepare.run) on this map first")
    try:
        man = json.loads(man_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise RuntimeError(f"cannot read {man_path}: {e}") from e
    if not isinstance(man, dict):
        raise RuntimeError(f"{man_path}: not a JSON object")
    fv = man.get("format_version")
    if fv != map_prep.FORMAT_VERSION:
        raise RuntimeError(f"{man_path}: format_version {fv!r} != {map_prep.FORMAT_VERSION} expected by this code "
                           f"(high_alt.map_prep {map_prep.__version__}); re-run code/preprocess with this code")
    if not man.get("maps"):
        raise RuntimeError(f"{man_path}: no maps listed")
    maps = [_resolve(m, preprocess_dir, map_dir, "map") for m in man["maps"]]
    missing = [str(p) for p in maps if not p.is_file()]
    if missing:
        raise RuntimeError(f"{man_path}: map file(s) missing: {', '.join(missing)}")
    root = _resolve(man.get("cache_root"), preprocess_dir, map_dir, "cache_root")
    if not root.is_dir():
        raise RuntimeError(f"{man_path}: cache folder missing: {root}")
    return {"maps": [str(p.absolute()) for p in maps], "cache_root": str(root.absolute()),
            "versions": man.get("versions"), "manifest": man}


def _check_sources(man, map_dir, found, check_hashes=False):
    """RuntimeError unless the manifest's source maps are exactly the maps found in map_dir (same relative paths and
    sizes; and SHA-256 when check_hashes)."""
    rec = {s["path"]: s for s in man.get("sources", [])}
    now = {_rel(p, map_dir): p for p in found}
    if set(rec) != set(now):
        raise RuntimeError(f"prepared for other map files: manifest {sorted(rec)}, {map_dir} has {sorted(now)}")
    for rel, p in now.items():
        if p.stat().st_size != rec[rel]["bytes"]:
            raise RuntimeError(f"{rel}: size {p.stat().st_size} != {rec[rel]['bytes']} when it was prepared")
        if check_hashes and cache.sha256(p) != rec[rel]["sha256"]:
            raise RuntimeError(f"{rel}: SHA-256 differs from when it was prepared")


def _inside(a, b) -> bool:
    a, b = os.path.realpath(a), os.path.realpath(b)
    return a == b or a.startswith(b.rstrip(os.sep) + os.sep)


def ensure_prepared(map_dir="/data/map", preprocess_dir="/data/preprocess", scratch_dir="/tmp/high_alt_prep", log=print,
                    verify=True, check_hashes=False) -> dict:
    """Serve start-up: the prepared maps to open, with the same return as load_manifest().

    Uses preprocess_dir when its manifest is valid and was made from exactly the maps now in map_dir (relative paths and
    sizes; check_hashes=True also re-hashes the source maps); else scratch_dir when a previous call in this container
    prepared it; else logs a warning and runs run(map_dir, scratch_dir) (start-up is untimed; v7 needed about 1 min per
    map on a laptop CPU). verify=True (default) also runs cache.verify on every map (SHA-256 of map and copies) and falls
    back on a CacheError; geo.open_map(maps, cache=True) verifies again. Never writes into preprocess_dir or map_dir.
    On return the cache root is set: cache.set_cache_root(result["cache_root"])."""
    t0 = time.perf_counter()
    for d, name in ((preprocess_dir, "preprocess_dir"), (map_dir, "map_dir")):
        if _inside(scratch_dir, d):
            raise ValueError(f"scratch_dir {scratch_dir} is inside {name} {d}, which must stay unwritten")
    found = find_maps(map_dir, log)
    for d, label in ((preprocess_dir, "preprocess output"), (scratch_dir, "scratch copy")):
        try:
            res = load_manifest(d, map_dir)
            _check_sources(res["manifest"], map_dir, found, check_hashes)
            cache.set_cache_root(res["cache_root"])
            if verify:
                for m in res["maps"]:
                    cache.verify(m, log=log)
        except (RuntimeError, OSError, ValueError, KeyError, TypeError) as e:   # cache.CacheError is a RuntimeError
            cache.set_cache_root(None)
            if label == "preprocess output" or Path(d, SUBDIR, MANIFEST).exists():
                log(f"WARNING: high_alt {label} in {d} not usable: {e}")
            continue
        log(f"high_alt maps from the {label} in {d} ({len(res['maps'])} map(s), cache {res['cache_root']}, "
            f"{time.perf_counter() - t0:.0f} s)")
        return res
    log(f"WARNING: high_alt: preparing the map now into {scratch_dir} (base copy + hashed cache; about 1 min per map "
        "on a CPU, more on the Jetson); /data/preprocess should have held it (run code/preprocess)")
    run(map_dir, scratch_dir, log=log)
    res = load_manifest(scratch_dir, map_dir)
    _check_sources(res["manifest"], map_dir, found)
    cache.set_cache_root(res["cache_root"])                  # run() verified every cache right after building it
    log(f"high_alt maps prepared in {scratch_dir} ({time.perf_counter() - t0:.0f} s)")
    return res


if __name__ == "__main__":   # python -m high_alt.map_prep.prepare [MAP_DIR [OUT_DIR]]
    run(*(sys.argv[1:3]))
