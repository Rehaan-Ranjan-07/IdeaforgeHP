"""Satellite index: every tile of every needed size, embedded with SAMF-D1. Built in the preparation window, then
EXTENDED as needed: more maps, more area. Existing tiles are never redone, except edge tiles that were partly empty
and can now get data from a newly added map.

Area (pick one):
  --whole            every tile position where the maps have data (coarse coverage mask; option B)
  --meta <csv>       only within radius + size/2 of the start positions (lat_sc, lon_sc) in the file
Tiles: map grid, step 0.4 x size, > 50 % no-data dropped, read straight to input_px (map overviews make this fast),
stretched 1-99 %. Several threads read the map while the GPU embeds.

Storage in <index_dir>:
  L<size>.npz              the first build of a size (older layout, kept as is)
  L<size>.x<k>.npz         extension shards, written every --shard-every chunks (a stop loses at most one shard)
  manifest.json            settings, the maps (in order), and which areas each size covers
Within a size a later file wins for the same tile position (pipeline.locate.Index does that).
Map order matters where scenes overlap (first file wins), so new maps must be ADDED AFTER the ones already used.

    python -m pipeline.build_index --map A.tif,B.tif,C.tif,D.tif --whole --max-size 1810 --config run_config.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from prep.config import PrepConfig
from prep.tiles import SatMap, centres, cut, to_map_xy

from .settings import PipeConfig

COVER_RES = 20.0            # m per cell of the coarse "where is there data" mask


def scene_id(path):
    p = Path(path)
    return p.parent.name or p.stem          # .../2684532111/BAND.tif -> 2684532111


def grid_keys(xy, step):
    """Tile centres are multiples of the step: integer grid keys identify a position exactly."""
    k = np.round(np.asarray(xy, float).reshape(-1, 2) / step).astype(np.int64)
    return k[:, 0] * 10_000_000 + k[:, 1]


def size_files(out, L):
    base = out / f"L{L}.npz"
    shards = sorted(out.glob(f"L{L}.x*.npz"), key=lambda p: int(p.stem.split(".x")[1]))
    return ([base] if base.exists() else []) + shards


class Coverage:
    """Coarse mosaic of where any map has data, read through the overviews; fraction of a square that has data."""

    def __init__(self, smap: SatMap):
        from rasterio.enums import Resampling
        from rasterio.windows import from_bounds
        x0, y0, x1, y1 = smap.bounds()
        self.x0, self.y1 = x0, y1
        W, H = int(np.ceil((x1 - x0) / COVER_RES)), int(np.ceil((y1 - y0) / COVER_RES))
        m = np.zeros((H, W), bool)
        for d in smap.ds:
            b = d.bounds
            c0, r0 = int((b.left - x0) // COVER_RES), int((y1 - b.top) // COVER_RES)
            c1, r1 = int(np.ceil((b.right - x0) / COVER_RES)), int(np.ceil((y1 - b.bottom) / COVER_RES))
            w = from_bounds(x0 + c0 * COVER_RES, y1 - r1 * COVER_RES, x0 + c1 * COVER_RES, y1 - r0 * COVER_RES, d.transform)
            a = d.read(1, window=w, out_shape=(r1 - r0, c1 - c0), resampling=Resampling.average, boundless=True,
                       fill_value=0)
            m[r0:r1, c0:c1] |= a > 0
        self.sat = np.pad(m.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        self.shape = m.shape
        print(f"coverage mask {W} x {H} cells of {COVER_RES:.0f} m: {m.mean() * 100:.0f} % of the box has data", flush=True)

    def frac(self, cs, L):
        H, W = self.shape
        c0 = np.clip(((cs[:, 0] - L / 2 - self.x0) / COVER_RES).astype(int), 0, W)
        c1 = np.clip(np.ceil((cs[:, 0] + L / 2 - self.x0) / COVER_RES).astype(int), 0, W)
        r0 = np.clip(((self.y1 - cs[:, 1] - L / 2) / COVER_RES).astype(int), 0, H)
        r1 = np.clip(np.ceil((self.y1 - cs[:, 1] + L / 2) / COVER_RES).astype(int), 0, H)
        s = self.sat[r1, c1] - self.sat[r0, c1] - self.sat[r1, c0] + self.sat[r0, c0]
        return s / np.maximum((r1 - r0) * (c1 - c0), 1)


def load_manifest(mpath, map_paths, a, pc, cfg, smap):
    """Read or create the manifest; migrate the first (single-area) layout; check settings and map order."""
    from .embedders import ckpt_of
    settings = dict(input_px=pc.input_px, step=cfg.tile_step_frac, max_nodata=cfg.tile_max_nodata,
                    stretch=list(cfg.stretch_pct), ckpt=Path(ckpt_of(pc)).name, crs=str(smap.crs))
    if pc.embedder != "d1":                              # the D1 indexes keep their original manifest settings
        settings["embedder"] = pc.embedder
    maps = [scene_id(p) for p in map_paths]
    if not mpath.exists():
        return dict(version=2, settings=settings, maps=maps, map_paths=",".join(map_paths), radius_m=pc.radius_m,
                    sizes=[], areas={}, dim=getattr(a, "dim", 8192)), [], False
    old = json.loads(mpath.read_text())
    if old.get("version") != 2:                         # first layout: {map, meta, radius_m, ..., sizes}
        old_maps = [scene_id(p) for p in old["map"].split(",")]
        old = dict(version=2, settings=dict(input_px=old["input_px"], step=old["step"], max_nodata=old["max_nodata"],
                                            stretch=old["stretch"], ckpt=Path(old["ckpt"]).name, crs=old["crs"]),
                   maps=old_maps, map_paths=old["map"], radius_m=old["radius_m"], sizes=old["sizes"],
                   areas={str(L): [f"legacy:{Path(old['meta']).name}"] for L in old["sizes"]},
                   size_maps={str(L): old_maps for L in old["sizes"]})
    if old["settings"] != settings:
        raise SystemExit(f"index settings differ: {old['settings']} vs {settings}; use another index_dir")
    if maps[:len(old["maps"])] != old["maps"]:
        raise SystemExit(f"maps must start with the ones already used, in order: {old['maps']} (got {maps})")
    grew = len(maps) > len(old["maps"])
    old_maps = old["maps"]
    old.update(maps=maps, map_paths=",".join(map_paths))
    return old, old_maps, grew


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True, help="map GeoTIFF(s), comma separated, old ones first")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--whole", action="store_true", help="every position where the maps have data")
    g.add_argument("--meta", help="metadata.csv whose start positions (lat_sc, lon_sc) set the area")
    ap.add_argument("--config", help="PipeConfig JSON")
    ap.add_argument("--max-size", type=float, default=1e9, help="skip tile sizes above this (m)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=256, help="tiles read ahead per embedding chunk")
    ap.add_argument("--shard-every", type=int, default=40, help="write a shard every N chunks")
    a = ap.parse_args()
    pc = PipeConfig.load(a.config)
    cfg = PrepConfig(out_px=pc.input_px)
    out = Path(pc.index_dir)
    out.mkdir(parents=True, exist_ok=True)
    map_paths = a.map.split(",")
    smap = SatMap(map_paths)
    mpath = out / "manifest.json"
    man, old_maps, grew = load_manifest(mpath, map_paths, a, pc, cfg, smap)
    if a.whole:
        area = "whole:" + "+".join(man["maps"])
        cover, sxy = Coverage(smap), None
    else:
        d = pd.read_csv(a.meta)
        sxy = np.unique(np.round(to_map_xy(smap, d.lat_sc, d.lon_sc), -1), axis=0)
        area = f"meta:{hashlib.md5(sxy.tobytes()).hexdigest()[:12]}:r{pc.radius_m:.0f}:" + "+".join(man["maps"])
        cover = None
    print(f"area {area}; maps {man['maps']}" + (f" (added {man['maps'][len(old_maps):]})" if grew else ""), flush=True)

    from .embedders import make_embedder
    model = make_embedder(pc)
    print(f"model {pc.embedder} ({model.dim}-d, {model.input_px} px) on {model.device}", flush=True)
    if man.get("dim", 8192) != model.dim:
        man["dim"] = model.dim
        mpath.write_text(json.dumps(man, indent=1))
    local = threading.local()

    def read(c):
        if not hasattr(local, "sm"):
            local.sm = SatMap(map_paths)
        t, m, nd = cut(local.sm, c[0], c[1], L, cfg)
        return t, nd

    for L in [s for s in cfg.tile_sizes_m if s <= a.max_size]:
        areas = man["areas"].setdefault(str(L), [])
        if area in areas:
            print(f"size {L} m: area already covered", flush=True)
            continue
        step = cfg.tile_step_frac * L
        cs = centres(smap, L, cfg, sxy, pc.radius_m)
        if cover is not None:
            cs = cs[cover.frac(cs, L) >= 1 - cfg.tile_max_nodata - 0.1]        # slack: the mask is coarse
        prev = man.setdefault("size_maps", {}).get(str(L))
        grew_L = prev is not None and len(prev) < len(man["maps"])     # this size's tiles predate a new map
        latest = {}                                     # tile position -> no-data fraction of its latest version
        for f in size_files(out, L):
            z = np.load(f)
            latest.update(zip(grid_keys(z["xy"], step).tolist(), z["nodata"].tolist()))
            del z
        have = set(latest)
        partial = {k for k, v in latest.items() if v > 0} if grew_L else set()   # a new map may fill these
        keys = grid_keys(cs, step)
        todo = cs[np.array([(k not in have) or (k in partial) for k in keys.tolist()], bool)] if len(cs) else cs
        print(f"size {L} m: {len(cs)} positions in the area, {len(have)} already in the index, "
              f"{len(todo)} to embed ({len(partial & set(keys.tolist()))} partly-empty edge tiles redone)", flush=True)
        if not len(todo):
            areas.append(area)
            man["sizes"] = sorted(set(man["sizes"]) | {L})
            man["size_maps"][str(L)] = man["maps"]
            mpath.write_text(json.dumps(man, indent=1))
            continue
        nxt = 1 + max([int(p.stem.split(".x")[1]) for p in out.glob(f"L{L}.x*.npz")] or [0])
        embs, xys, nds, t0, kept = [], [], [], time.time(), 0

        def flush():
            nonlocal embs, xys, nds, nxt
            if xys:
                np.savez(out / f"L{L}.x{nxt}.npz", emb=np.concatenate(embs), xy=np.concatenate(xys),
                         nodata=np.concatenate(nds))
                nxt += 1
            embs, xys, nds = [], [], []

        with ThreadPoolExecutor(a.threads) as ex:
            for ci, i in enumerate(range(0, len(todo), a.chunk)):
                part_c = todo[i:i + a.chunk]
                res = list(ex.map(read, part_c))
                keep = [j for j, (_, nd) in enumerate(res) if nd <= cfg.tile_max_nodata]
                if keep:
                    embs.append(model.tiles([res[j][0] for j in keep]).astype(np.float16))
                    xys.append(part_c[keep])
                    nds.append(np.array([res[j][1] for j in keep], np.float32))
                    kept += len(keep)
                if ci % a.shard_every == a.shard_every - 1:
                    flush()
                n = i + len(part_c)
                if ci % 10 == 0 or n == len(todo):
                    r = n / max(time.time() - t0, 1e-6)
                    print(f"  size {L} m: {n}/{len(todo)} tiles, {r:.1f}/s, ~{(len(todo) - n) / max(r, 1e-6) / 60:.0f} "
                          f"min left", flush=True)
        flush()
        areas.append(area)
        man["sizes"] = sorted(set(man["sizes"]) | {L})
        man["size_maps"][str(L)] = man["maps"]
        mpath.write_text(json.dumps(man, indent=1))
        print(f"size {L} m: {kept} new tiles kept in {(time.time() - t0) / 60:.1f} min", flush=True)
    tot = sum(f.stat().st_size for f in out.glob("L*.npz"))
    print(f"index {out}: {tot / 1e9:.2f} GB on disk", flush=True)


if __name__ == "__main__":
    main()
