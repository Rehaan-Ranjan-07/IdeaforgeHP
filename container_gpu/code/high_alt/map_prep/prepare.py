"""Preprocess the maps once: /data/map -> /data/preprocess/high_alt/.

For every GeoTIFF in map_dir (*.tif / *.tiff in any sub-folder, sorted by path; `map_cache/` and `ppt_derived/` are
skipped, unreadable or CRS-less files are skipped with a warning):
  1. Base copy: a map finer than base_res (0.56 m; the final map is Cartosat-3 PAN at 0.28 m) is mean-averaged down by
     k = round(base_res / pixel) -> <out>/high_alt/maps/<name>.base.tif (uint16). Coarser maps are used from map_dir.
  2. Hashed map cache of the map to open: <out>/high_alt/map_cache/<cache name>.x2 ... .x16.tif (cache.LEVELS) +
     <cache name>.cache.json (cache.py), verified; <cache name> is <name>.base for a base copy, else <name>.
  3. <out>/high_alt/manifest.json, written last (a failed run leaves none): format_version, component versions, source
     maps (relative path, size, SHA-256), the maps to open and the cache root as paths relative to
     {"base": "preprocess" | "map"} (so that the output remains valid when preprocessing runs on another machine with the
     same /data layout), base_res, timings.
<name> is artefact_name(path relative to map_dir): the file stem for a map at the top of map_dir, else its sub-folders and
stem joined by "__" (268234931/BAND.tif -> 268234931__BAND), so same-named files in different sub-folders get their own
artefacts. Serve looks the cache up under the same names (load_manifest()["cache_names"]).

Only with run(build_coarse=True), which code/preprocess does not use: also <out>/high_alt/coarse_feat/, the precomputed
coarse CFOG features of the whole map (coarse_feat.py); a failure there is only a warning; manifest key coarse_feat
(None otherwise).

API used by runner/serve.py:
  run(map_dir, out_dir, log) -> manifest dict
  load_manifest(preprocess_dir, map_dir) -> {"maps", "cache_root", "cache_names", "versions", "manifest"}
  ensure_prepared(map_dir, preprocess_dir, scratch_dir, log) -> load_manifest result, and leaves
      cache.set_cache_root(result["cache_root"], result["cache_names"]) set; RuntimeError when the preprocessing output is
      missing or does not match (only with GEOLOC_PREP_AT_SERVE=1, for tests, it falls back to run() into scratch_dir).
      Never writes to preprocess_dir or map_dir.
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

MAP_EXT = {".tif", ".tiff"}
SKIP_DIRS = {cache.CACHE_DIR, "ppt_derived"}   # derived-output folders, never maps
BASE_RES = 0.56                                # metres
SUBDIR = "high_alt"                            # under <preprocess dir>
MAPS_SUBDIR = "maps"
CACHE_SUBDIR = "map_cache"
MANIFEST = "manifest.json"


def find_maps(map_dir, log=print):
    """Return the map GeoTIFFs in map_dir (any sub-folder, symlinks followed), sorted by path.

    Files that cannot be opened or have no CRS are skipped with a warning. Raises RuntimeError when none is left.
    """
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


def artefact_name(rel) -> str:
    """Return the name of a map file's artefacts from its path relative to the map folder: the stem for a file at the top
    of the folder, else its sub-folders and stem joined by "__" (268234931/BAND.tif -> 268234931__BAND)."""
    r = Path(rel)
    return "__".join(r.parent.parts + (r.stem,))


def cache_name(rel, base_copy) -> str:
    """Return the name of a map's cache files: <name>.base for a base copy, <name> for a map used as it is.

    run() names the base copy and the cache with it; load_manifest() gives serve the same names.
    """
    return artefact_name(rel) + (".base" if base_copy else "")


def base_factor(path, base_res=BASE_RES) -> int:
    """Return k = round(base_res / pixel size); k < 2 means the map is used as it is."""
    import rasterio
    if not base_res or base_res <= 0:
        return 1
    from high_alt.map_prep.geo import pixel_size_m
    with rasterio.open(path) as ds:
        return int(round(base_res / pixel_size_m(ds)))


def base_copy(path, out, base_res=BASE_RES, strip=1024, log=print):
    """Write the k x k plain-average base copy to `out` (always rebuilt) and return the file to use.

    The copy is greyscale from the visible bands, uint16, no-data value 0, deflate, 512 px tiles. The original file is returned
    if it is not finer than base_res.
    """
    import rasterio
    from rasterio.windows import Window as RWindow
    from high_alt.map_prep.geo import visible_bands
    path, out = Path(path), Path(out)
    from high_alt.map_prep.geo import pixel_size_m
    with rasterio.open(path) as ds:
        res = pixel_size_m(ds)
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
                small = img.reshape(nr // k, k, W, k).mean(axis=(1, 3))       # area average, as in prep_cartosat
                dst.write(np.clip(small, 0, 65535).astype(np.uint16), 1, window=RWindow(0, r0 // k, W, nr // k))
        log(f"  {path.name}: {res:.2f} m -> {out.name} {res * k:.2f} m ({W}x{H} px, "
            f"{out.stat().st_size / 1e6:.0f} MB, {time.perf_counter() - t:.0f} s)")
    return str(out)


def _versions():
    """Return (high_alt.versions(), None); on failure, the versions of the components that import, plus the error."""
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


def run(map_dir="/data/map", out_dir="/data/preprocess", log=print, base_res=BASE_RES, build_coarse=False) -> dict:
    """Prepare every map in map_dir into <out_dir>/high_alt/ and return the manifest.

    coarse_feat/ is built only when build_coarse=True (default False). Raises RuntimeError or cache.CacheError on failure;
    a failure of the coarse features alone is only a warning (manifest coarse_feat None).
    """
    t_all = time.perf_counter()
    map_dir, out_dir = Path(map_dir), Path(out_dir)
    root = out_dir / SUBDIR
    man_path = root / MANIFEST
    root.mkdir(parents=True, exist_ok=True)
    if man_path.exists():
        man_path.unlink()                                   # a failed run must not leave a valid manifest
    versions, versions_error = _versions()
    if versions_error:
        log(f"WARNING: {versions_error}; recording the component versions that import")
    log(f"high_alt map preprocessing {map_prep.__version__} (FORMAT_VERSION {map_prep.FORMAT_VERSION}): "
        f"{map_dir} -> {root}, base resolution {base_res} m")

    # Plan first, before anything is written: which maps are base-copied and the cache file names.
    maps = find_maps(map_dir, log)
    plan = []
    for p in maps:
        k = base_factor(p, base_res)
        name = cache_name(_rel(p, map_dir), k >= 2)
        use = root / MAPS_SUBDIR / f"{name}.tif" if k >= 2 else p
        plan.append((p, k, use, name))
    stems = {}
    for p, _k, _use, name in plan:
        if name in stems:
            raise RuntimeError(f"two maps would share the cache / base-copy name {name!r}: {stems[name]} and "
                               f"{p}; rename one of them")
        stems[name] = p
    names = {use: name for _p, _k, use, name in plan}
    log(f"{len(maps)} map file(s): " + ", ".join(f"{_rel(p, map_dir)} ({'base copy x' + str(k) if k >= 2 else 'as is'})"
                                                  for p, k, _, _ in plan))

    cache_dir = root / CACHE_SUBDIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    prev_root = cache.get_cache_root()
    cache.set_cache_root(cache_dir, names)
    sources, to_open, timings = [], [], {}
    try:
        for p, k, use, _name in plan:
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
        coarse = None
        if build_coarse:                       # 7.2.0: needs the cache root set because it reads the cached copies
            from high_alt.map_prep import coarse_feat
            t = time.perf_counter()
            log(f"building precomputed coarse features (ladder {coarse_feat.LADDER[0]}-{coarse_feat.LADDER[-1]} m) ...")
            try:
                opened = [Path(out_dir) / m["path"] if m["base"] == "preprocess" else Path(map_dir) / m["path"]
                          for m in to_open]
                cman = coarse_feat.build(opened, root / coarse_feat.SUBDIR, log=log)
                coarse = dict(base="preprocess", path=_rel(root / coarse_feat.SUBDIR, out_dir),
                              levels=len(cman["levels"]), bytes=cman["total_bytes"])
            except Exception as e:  # noqa: BLE001  (optional speed-up: never fails the map preparation)
                import shutil
                shutil.rmtree(root / coarse_feat.SUBDIR, ignore_errors=True)    # no half-built levels left on disk
                log(f"WARNING: precomputed coarse features failed ({type(e).__name__}: {e}); serve will compute "
                    "the coarse features on the fly")
            timings["coarse_feat_s"] = round(time.perf_counter() - t, 2)
    finally:
        cache.set_cache_root(prev_root)

    timings["total_s"] = round(time.perf_counter() - t_all, 2)
    man = dict(format_version=map_prep.FORMAT_VERSION, created=time.strftime("%Y-%m-%dT%H:%M:%S"),
               versions=versions, versions_error=versions_error,
               host=dict(machine=platform.machine(), python=platform.python_version(), numpy=np.__version__,
                         opencv=cv2.__version__, rasterio=_mod_version("rasterio")),
               base_res=base_res, cache_version=cache.CACHE_VERSION, cache_levels=list(cache.LEVELS),
               sources=sources, maps=to_open, cache_root=dict(base="preprocess", path=_rel(cache_dir, out_dir)),
               coarse_feat=coarse, timings=timings)
    tmp = man_path.with_name(MANIFEST + ".tmp")
    tmp.write_text(json.dumps(man, indent=1), encoding="utf-8")
    os.replace(tmp, man_path)
    log(f"wrote {man_path} ({len(to_open)} map(s), {timings['total_s']:.0f} s)")
    return man


def _mod_version(name):
    """Return a module's __version__, or None if it does not import."""
    try:
        return importlib.import_module(name).__version__
    except Exception:  # noqa: BLE001
        return None


def _resolve(entry, preprocess_dir, map_dir, what):
    """Resolve a manifest path entry {"base", "path"} to an absolute path; RuntimeError for a malformed entry."""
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
    """Read and check <preprocess_dir>/high_alt/manifest.json (no hashing; cache.verify does that).

    Returns {"maps": absolute paths in order, "cache_root": absolute path, "cache_names": {map path: cache name} (as run()
    named them; pass to cache.set_cache_root), "coarse_feat": absolute path or None, "versions": at preprocessing time,
    "manifest": raw dict}. Raises RuntimeError when the manifest is missing, unreadable, of another FORMAT_VERSION, or
    names a missing file.
    """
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
    names = {str(p.absolute()): cache_name(m["source"], m["base"] == "preprocess")
             for p, m in zip(maps, man["maps"]) if isinstance(m.get("source"), str)}   # no source: cache.py uses the stem
    missing = [str(p) for p in maps if not p.is_file()]
    if missing:
        raise RuntimeError(f"{man_path}: map file(s) missing: {', '.join(missing)}")
    root = _resolve(man.get("cache_root"), preprocess_dir, map_dir, "cache_root")
    if not root.is_dir():
        raise RuntimeError(f"{man_path}: cache folder missing: {root}")
    cf = man.get("coarse_feat")
    cf_dir = _resolve(cf, preprocess_dir, map_dir, "coarse_feat") if cf else None
    return {"maps": [str(p.absolute()) for p in maps], "cache_root": str(root.absolute()), "cache_names": names,
            "coarse_feat": str(cf_dir.absolute()) if cf_dir is not None and cf_dir.is_dir() else None,
            "versions": man.get("versions"), "manifest": man}


def _check_sources(man, map_dir, found, check_hashes=False):
    """Raise RuntimeError unless the manifest's sources are exactly the maps in map_dir.

    Compared: relative paths, sizes and, if check_hashes, SHA-256.
    """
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
    """Return True if path a is b or lies inside b (symlinks resolved)."""
    a, b = os.path.realpath(a), os.path.realpath(b)
    return a == b or a.startswith(b.rstrip(os.sep) + os.sep)


def ensure_prepared(map_dir="/data/map", preprocess_dir="/data/preprocess", scratch_dir="/tmp/high_alt_prep", log=print,
                    verify=True, check_hashes=False) -> dict:
    """Check the preprocessing output at serve start-up; return the load_manifest() result and leave the cache root set.

    Serve loads the artefacts that the preprocessing pipeline wrote (end-term guidelines 1.1 / 1.3: ideaForge runs
    code/preprocess on the GPU server, and the containers only load its output). This checks that preprocess_dir holds a
    manifest of this FORMAT_VERSION for exactly the maps now in map_dir (paths, sizes, SHA-256 if check_hashes), that every
    map copy and the cache folder exist, and, with verify=True, runs cache.verify for each map. If everything is present,
    it returns at once. If anything essential is missing or does not match, it raises RuntimeError naming it; serve never
    builds map artefacts by default (pipeline_high then answers no_match for every high-altitude frame).
    GEOLOC_PREP_AT_SERVE=1 (local tests only) restores the old fallback: a scratch copy from an earlier call, else
    run(map_dir, scratch_dir). The optional precomputed coarse features may be absent (serve then computes them per
    frame). Never writes to preprocess_dir or map_dir.
    """
    t0 = time.perf_counter()
    for d, name in ((preprocess_dir, "preprocess_dir"), (map_dir, "map_dir")):
        if _inside(scratch_dir, d):
            raise ValueError(f"scratch_dir {scratch_dir} is inside {name} {d}, which must stay unwritten")
    at_serve = os.environ.get("GEOLOC_PREP_AT_SERVE", "0") == "1"
    found = find_maps(map_dir, log)
    why = None
    for d, label in ((preprocess_dir, "preprocess output"), (scratch_dir, "scratch copy"))[:2 if at_serve else 1]:
        try:
            res = load_manifest(d, map_dir)
            _check_sources(res["manifest"], map_dir, found, check_hashes)
            cache.set_cache_root(res["cache_root"], res["cache_names"])
            if verify:
                for m in res["maps"]:
                    cache.verify(m, log=log)
        except (RuntimeError, OSError, ValueError, KeyError, TypeError) as e:   # cache.CacheError is a RuntimeError
            cache.set_cache_root(None)
            if label == "preprocess output":
                why = e
                log(f"WARNING: high_alt {label} in {d} not usable: {e}")
            elif Path(d, SUBDIR, MANIFEST).exists():
                log(f"WARNING: high_alt {label} in {d} not usable: {e}")
            continue
        log(f"high_alt maps from the {label} in {d} ({len(res['maps'])} map(s), cache {res['cache_root']}, "
            f"{time.perf_counter() - t0:.0f} s)")
        return res
    if not at_serve:
        raise RuntimeError(f"high_alt map artefacts missing or not matching the map in {map_dir}: {why}. Serve does not build "
                           f"them: run code/preprocess on this map first (it writes {Path(preprocess_dir) / SUBDIR})")
    log(f"WARNING: high_alt: GEOLOC_PREP_AT_SERVE=1, preparing the map now into {scratch_dir} (base copy + hashed cache; about "
        "1 min per map on a CPU, more on the Jetson); /data/preprocess should have held it (run code/preprocess)")
    run(map_dir, scratch_dir, log=log, build_coarse=False)   # /tmp is in RAM, so no precomputed coarse features here
    res = load_manifest(scratch_dir, map_dir)
    _check_sources(res["manifest"], map_dir, found)
    cache.set_cache_root(res["cache_root"], res["cache_names"])   # run() already verified every cache
    log(f"high_alt maps prepared in {scratch_dir} ({time.perf_counter() - t0:.0f} s)")
    return res


if __name__ == "__main__":   # python -m high_alt.map_prep.prepare [MAP_DIR [OUT_DIR]]
    run(*(sys.argv[1:3]))
