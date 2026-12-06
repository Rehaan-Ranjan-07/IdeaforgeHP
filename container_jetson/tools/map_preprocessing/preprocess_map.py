#!/usr/bin/env python3
"""map_preprocessing (from final_highalt map_preprocessing_v11): DEM tiles and map cache for a satellite map. Host-side tool,
needs the internet for the DEM; NOT part of code/ (the evaluation runs offline; serve reads the DEM from <models>/dem).

  1  MAP CACHE   the container pipeline's own cache (high_alt.map_prep.cache: x2 / x4 / x8, uncompressed, SHA-256 manifest,
                 cache version 1) in <map folder>/map_cache/, so it is exactly the cache the pipeline verifies. A map finer
                 than --base-res (organisers' Cartosat-3 0.28 m) is first averaged down to 0.56 m with
                 high_alt.map_prep.prepare.base_copy (<map folder>/ppt_derived/<stem>.base.tif). A valid cache is only
                 verified; an invalid / other-version / half-written one is rebuilt.
                 (v11 itself writes a version 2 cache with x2..x16 for code_v10/v11_maplevels, which this pipeline refuses;
                 its map_cache.py is therefore not used.) code/preprocess builds the cache serve actually loads (under
                 /data/preprocess/high_alt/); this step is for host-side checks and x86 runs against the map folder.
  2  DEM         the 1 deg Copernicus GLO-30 tiles (30 m, public AWS bucket, no login) that cover the map(s) are worked out from
                 the GeoTIFF's own coordinates and downloaded into --dem-dir (default container_jetson/models/dem, where
                 serve's find_dem looks; 4 in parallel, retried, resumable). Tiles that already exist and read fine are kept.
                 Sea / missing tiles (HTTP 403/404) are skipped.

    python3 tools/map_preprocessing/preprocess_map.py --map map1.tif[,map2.tif|maps.zip]            # both steps
    python3 tools/map_preprocessing/preprocess_map.py --map map1.tif --no-cache                     # DEM only

A .zip holding GeoTIFFs works too (read in place for the extent, unzipped to --work-dir for the cache).
Both steps run at once (DEM downloads while the cache builds). A failure in one never stops the other; the exit code is 0
only if every requested step is complete, and re-running the same command continues where it stopped.
At the end it prints the files it produced and writes map_preprocessing_summary.json (--summary, default ./).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
import traceback
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")      # CPU only
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "0")
HERE = Path(__file__).resolve().parent
CONTAINER = HERE.parents[1]                               # container_jetson/
sys.path.insert(0, str(CONTAINER / "code"))               # high_alt, as mounted at /data/code

import numpy as np  # noqa: E402

from high_alt.map_prep import cache  # noqa: E402

VERSION = "map_preprocessing_v11 (container_jetson port)"
DEFAULT_DEM_DIR = CONTAINER / "models" / "dem"
COP_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM/"
           "Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif")


def log(*a):
    print(*a, flush=True)


class Fail(Exception):
    """A step failed in a way the user can read and fix; never a traceback."""


# ------------------------------------------------------------------------------------------------ map inputs
def expand_maps(entries):
    """[(readable path, zip or None, inner name)]: a .tif as it is, a .zip -> every GeoTIFF inside (GDAL /vsizip/)."""
    out = []
    for e in entries:
        e = e.strip()
        if not e:
            continue
        p = Path(os.path.abspath(os.path.expanduser(e)))      # NOT resolve(): a symlinked map keeps its cache next to the link
        if not p.exists():
            raise Fail(f"map not found: {p}")
        if p.suffix.lower() == ".zip":
            p = p.resolve()
            with zipfile.ZipFile(p) as z:
                inner = [n for n in z.namelist() if n.lower().endswith((".tif", ".tiff")) and not n.startswith("__MACOSX")]
            if not inner:
                raise Fail(f"no GeoTIFF inside {p}")
            out += [(f"/vsizip/{p}/{n}", str(p), n) for n in inner]
        else:
            out.append((str(p), None, None))
    if not out:
        raise Fail("no map given")
    return out


def extract_maps(items, dest: Path):
    """Unzip zipped maps into dest (windowed reads need a plain file); plain maps are returned as they are."""
    if any(zp is not None for _, zp, _ in items):         # only when there is something to unzip
        dest.mkdir(parents=True, exist_ok=True)
    res = []
    for path, zp, inner in items:
        if zp is None:
            res.append(path)
            continue
        tgt = dest / Path(inner).name
        with zipfile.ZipFile(zp) as z:
            size = z.getinfo(inner).file_size
            if not (tgt.is_file() and tgt.stat().st_size == size):
                need = size - (tgt.stat().st_size if tgt.exists() else 0)
                if shutil.disk_usage(dest).free < need * 1.05 + (1 << 28):
                    raise Fail(f"not enough free disk space in {dest} to unzip {inner} ({size / 1e9:.1f} GB)")
                part = tgt.with_suffix(".part")
                with z.open(inner) as src, open(part, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 22)
                part.replace(tgt)
                log(f"  unzipped {inner} -> {tgt}")
        res.append(str(tgt))
    return res


def map_bounds_latlon(path):
    """(south, west, north, east) in degrees from the GeoTIFF's own CRS and transform."""
    import rasterio
    from rasterio.warp import transform_bounds
    try:
        with rasterio.open(path) as ds:
            if ds.crs is None:
                raise Fail(f"{Path(path).name} has no CRS (not georeferenced), the DEM area cannot be worked out")
            from high_alt.map_prep.geo import pixel_size_m          # metres also for lat/lon maps
            west, south, east, north = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds, densify_pts=21)
            log(f"map {Path(path).name}: {ds.crs.to_string()}, {ds.width}x{ds.height} px, pixel {pixel_size_m(ds):.3f} m, "
                f"{ds.count} band(s), lat {south:.4f}..{north:.4f}, lon {west:.4f}..{east:.4f}")
    except Fail:
        raise
    except Exception as e:  # noqa: BLE001
        raise Fail(f"cannot read {path}: {e}") from e
    return south, west, north, east


# ------------------------------------------------------------------------------------------------ 1 map cache
def base_copy(path, base_res=0.56, strip=1024):
    """A map finer than base_res -> <map folder>/ppt_derived/<stem>.base.tif, written by the pipeline's own
    high_alt.map_prep.prepare.base_copy (k = round(base_res / pixel) k x k area average of the visible-band gray, uint16;
    pixel size in metres also for lat/lon maps). Returns the file to use (the original if it is not finer)."""
    import rasterio
    from rasterio.windows import Window as RWindow
    from high_alt.map_prep import prepare
    path = Path(path)
    k = prepare.base_factor(path, base_res)
    if k < 2:
        return str(path)
    out = path.parent / "ppt_derived" / f"{path.stem}.base.tif"
    out.parent.mkdir(exist_ok=True)
    if out.exists() and out.stat().st_mtime > path.stat().st_mtime:
        try:
            with rasterio.open(out) as o:
                o.read(1, window=RWindow(0, 0, min(64, o.width), min(64, o.height)))
            log(f"  {out.name} exists (newer than the map): reused")
            return str(out)
        except Exception:  # noqa: BLE001
            log(f"  {out.name} unreadable: rebuilt")
    with rasterio.open(path) as ds:
        W, H = ds.width // k, ds.height // k
    if shutil.disk_usage(out.parent).free < W * H * 2 * 1.1 + (1 << 28):
        raise Fail(f"not enough free disk space in {out.parent} for the {base_res} m base copy")
    part = out.with_suffix(".part.tif")                   # a stopped run never leaves a half-written base copy
    prepare.base_copy(path, part, base_res=base_res, strip=strip, log=log)
    part.replace(out)
    return str(out)


def map_cache_for(path):
    """verify the cache of one map, (re)build it when missing / old / invalid / half written. Returns the manifest."""
    p = Path(path)
    man = cache.paths_for(p)[1]
    if man.is_file():
        try:
            cache.verify(p, log=lambda *x: None)
            log(f"  map cache of {p.name}: valid (SHA-256 verified), kept")
            return cache.manifest(p)
        except Exception as e:  # noqa: BLE001
            log(f"  map cache of {p.name} invalid (...{str(e)[-160:]}): rebuilding")       # the reason is at the end
            man.unlink(missing_ok=True)
    import rasterio
    with rasterio.open(p) as ds:
        need = ds.width * ds.height * ds.count * np.dtype(ds.dtypes[0]).itemsize * 0.40       # x2/x4/x8 uncompressed ~ 0.33 of the map
    free = shutil.disk_usage(p.parent).free
    if free < need:
        raise Fail(f"not enough free disk space in {p.parent} for the cache of {p.name}: about {need / 1e9:.1f} GB needed, "
                   f"{free / 1e9:.1f} GB free")
    t0 = time.perf_counter()
    log(f"  building the x{'/x'.join(map(str, cache.LEVELS))} cache of {p.name} ...")
    last = [0.0]

    def prog(msg):
        if time.perf_counter() - last[0] > 20:
            last[0] = time.perf_counter()
            log(msg)
    cache.build(p, log=prog)
    cache.verify(p, log=lambda *x: None)
    log(f"  map cache of {p.name}: built and verified ({time.perf_counter() - t0:.0f} s)")
    return cache.manifest(p)


def step_cache(maps, base_res):
    out = []
    for m in maps:
        p = base_copy(m, base_res) if base_res > 0 else m
        out.append(dict(map=str(m), used=str(p), cache=map_cache_for(p)))
    return out


# ------------------------------------------------------------------------------------------------ 2 DEM
def tile_list(s, w, n, e):
    """1 deg tiles (lat, lon of the south-west corner) that cover the box; a box edge exactly on a degree adds no tile."""
    eps = 1e-9
    las = range(math.floor(s + eps), max(math.ceil(n - eps), math.floor(s + eps) + 1))
    los = range(math.floor(w + eps), max(math.ceil(e - eps), math.floor(w + eps) + 1))
    return [(la, lo) for la in las for lo in los]


def cop_name(la, lo):
    return f"Copernicus_DSM_COG_10_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM.tif"


def valid_dem_tile(p):
    import rasterio
    try:
        with rasterio.open(p) as ds:
            if ds.count != 1 or ds.crs is None or not ds.crs.is_geographic:
                return False
            ds.read(1, window=rasterio.windows.Window(0, 0, min(64, ds.width), min(64, ds.height)))
            ds.read(1, window=rasterio.windows.Window(max(ds.width - 64, 0), max(ds.height - 64, 0), min(64, ds.width), min(64, ds.height)))
        return True
    except Exception:  # noqa: BLE001
        return False


def download(url, dst, tries=5):
    """True = downloaded, False = no such tile (HTTP 403/404: open sea), raises Fail after the retries."""
    dst = Path(dst)
    part = dst.with_suffix(".part")
    err = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
                size = int(r.headers.get("Content-Length", 0))
                shutil.copyfileobj(r, f, 1 << 20)
            if size and part.stat().st_size != size:
                raise IOError(f"got {part.stat().st_size} of {size} bytes")
            part.replace(dst)
            return True
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                part.unlink(missing_ok=True)
                return False
            err = e
        except Exception as e:  # noqa: BLE001
            err = e
        part.unlink(missing_ok=True)
        if k < tries - 1:
            log(f"    retry {k + 1}/{tries - 1} for {dst.name}: {err}")
            time.sleep(3 * (k + 1))
    raise Fail(f"download failed after {tries} tries: {url} ({err}). Check the internet connection and run the same command again.")


def step_dem(bounds, dem_dir: Path):
    s = min(b[0] for b in bounds)
    w = min(b[1] for b in bounds)
    n = max(b[2] for b in bounds)
    e = max(b[3] for b in bounds)
    dem_dir.mkdir(parents=True, exist_ok=True)
    tiles = tile_list(s, w, n, e)
    log(f"DEM area (from the map coordinates): lat {s:.4f}..{n:.4f}, lon {w:.4f}..{e:.4f} -> {len(tiles)} tile(s) of 1 x 1 deg")
    failed, missing = [], []

    def one(t):
        la, lo = t
        f = dem_dir / cop_name(la, lo)
        if f.exists() and valid_dem_tile(f):
            return t, f"  {f.name}: already there", "ok"
        f.unlink(missing_ok=True)
        try:
            ok = download(COP_URL.format(ns="N" if la >= 0 else "S", lat=abs(la), ew="E" if lo >= 0 else "W", lon=abs(lo)), f)
        except Fail as ex:
            return t, f"  {f.name}: {ex}", "fail"
        if not ok:
            return t, f"  {f.name}: no tile on the server (open sea?)", "none"
        if not valid_dem_tile(f):
            f.unlink(missing_ok=True)
            return t, f"  {f.name}: downloaded file unreadable, removed", "fail"
        return t, f"  {f.name}: downloaded {f.stat().st_size / 1e6:.0f} MB", "ok"
    with ThreadPoolExecutor(4) as ex:
        for t, line, st in ex.map(one, tiles):
            log(line)
            (failed if st == "fail" else missing if st == "none" else []).append(t)
    have = sorted(p for p in dem_dir.glob("*.tif") if valid_dem_tile(p))
    # coverage: ground height at a 7 x 7 grid over every map box
    import rasterio
    cover = None
    if have:
        srcs = [rasterio.open(p) for p in have]
        try:
            pts_n = pts_ok = 0
            for (bs, bw, bn, be) in bounds:
                for la in np.linspace(bs, bn, 7):
                    for lo in np.linspace(bw, be, 7):
                        pts_n += 1
                        for d in srcs:
                            l, b, r, t = d.bounds
                            if l <= lo < r and b <= la < t:
                                v = next(d.sample([(lo, la)]))[0]
                                if not (d.nodata is not None and v == d.nodata) and np.isfinite(v):
                                    pts_ok += 1
                                break
            cover = pts_ok / max(pts_n, 1)
        finally:
            for d in srcs:
                d.close()
        log(f"DEM: {len(have)} valid tile(s) in {dem_dir}; ground height found at {100 * cover:.0f}% of a 7x7 grid over the map(s)")
        if cover < 0.99:
            log("WARNING: part of the map has no DEM height (sea, or a missing tile); the pipeline then runs without terrain height there")
    if failed:
        raise Fail(f"{len(failed)} DEM tile(s) could not be downloaded: {[cop_name(*t) for t in failed]}; run the same command again")
    if not have:
        raise Fail("no DEM tile for this area (all tiles missing on the server)")
    return dict(dem_dir=str(dem_dir), tiles=[p.name for p in have], no_tile_on_server=[cop_name(*t) for t in missing],
                coverage=cover, box=dict(south=s, west=w, north=n, east=e))


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--map", required=True, help="satellite map GeoTIFF(s) or .zip(s) holding them, comma separated")
    ap.add_argument("--dem-dir", default=str(DEFAULT_DEM_DIR),
                    help=f"where the DEM tiles go (default {DEFAULT_DEM_DIR}: <models>/dem, read by serve)")
    ap.add_argument("--base-res", type=float, default=0.56,
                    help="maps finer than this (m) are first averaged down to it (default 0.56, as every tested number); 0 = keep")
    ap.add_argument("--work-dir", default=None, help="where zipped maps are unzipped (default: next to the zip)")
    ap.add_argument("--no-cache", action="store_true", help="skip the map cache (DEM only)")
    ap.add_argument("--no-dem", action="store_true", help="skip the DEM download (map cache only)")
    ap.add_argument("--summary", default="map_preprocessing_summary.json",
                    help="summary JSON (default ./map_preprocessing_summary.json; keep it out of code/ and models/)")
    a = ap.parse_args()
    if a.no_cache and a.no_dem:
        ap.error("--no-cache and --no-dem together leave nothing to do")
    t0 = time.perf_counter()
    steps = [s for s, off in (("cache", a.no_cache), ("dem", a.no_dem)) if not off]
    log(f"== {VERSION}: " + " + ".join({"cache": f"map cache x{'/x'.join(map(str, cache.LEVELS))} (version "
                                                 f"{cache.CACHE_VERSION})", "dem": "DEM download"}[s] for s in steps))
    try:
        items = expand_maps(a.map.split(","))
        read_in_place = [p for p, _, _ in items]
        bounds = [map_bounds_latlon(p) for p in read_in_place]
    except Fail as e:
        log(f"ERROR: {e}")
        return 2
    summary = dict(version=VERSION, started=time.strftime("%Y-%m-%d %H:%M:%S"), steps=steps, levels=list(cache.LEVELS),
                   cache_version=cache.CACHE_VERSION, base_res=a.base_res)
    errors = []

    def do_dem():
        return step_dem(bounds, Path(a.dem_dir).expanduser().resolve())

    def do_cache():
        dest = Path(a.work_dir).expanduser().resolve() if a.work_dir else Path(items[0][1] or items[0][0]).parent / "maps_unzipped"
        maps = extract_maps(items, dest)
        return step_cache(maps, a.base_res)

    with ThreadPoolExecutor(2) as ex:
        futs = {k: ex.submit({"dem": do_dem, "cache": do_cache}[k]) for k in ("dem", "cache") if k in steps}
    for k, f in futs.items():
        try:
            summary[k] = f.result()
        except Fail as e:
            errors.append(f"{k}: {e}")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{k}: unexpected {type(e).__name__}: {e}")
            traceback.print_exc()
    summary["errors"] = errors
    summary["seconds"] = round(time.perf_counter() - t0)
    if "cache" in summary:
        log("\nmap(s) with a verified cache (x86 runs: --map " + ",".join(c["used"] for c in summary["cache"]) + ")")
    if "dem" in summary:
        log(f"DEM: {summary['dem']['dem_dir']} (serve reads <models>/dem, i.e. /data/models/dem in the container)")
    outp = Path(a.summary).expanduser().resolve()
    try:
        outp.write_text(json.dumps(summary, indent=1, default=str))
        log(f"summary: {outp}")
    except OSError:
        pass
    for er in errors:
        log("ERROR: " + er)
    log(f"{'FINISHED with errors (run the same command again to continue)' if errors else 'FINISHED OK'} in {summary['seconds']} s")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
