"""Satellite map -> square tiles at every size, each out_px x out_px, for the embedder (A's scheme, extended).

  map GeoTIFF(s) (one CRS; Cartosat PAN 16-bit, nodata 0)
   -> per tile size L: grid of centres, north-up on the MAP GRID, step = tile_step_frac x L
      (only where it matters: within `radius_m` + L/2 of any search centre, or the whole map)
   -> each tile read straight to out_px x out_px with area averaging (no full-resolution copy in memory)
   -> drop tiles with more than tile_max_nodata no-data; 1-99 % stretch over valid pixels; no-data = 0

cut() is the single function that makes a tile; the UAV check uses it too (a tile at the TRUE position), so
the check sees exactly what the embedder will see.

    python -m prep.tiles --map BAND.tif --meta metadata.csv --out tiles_index.csv [--dump 20]
"""
from __future__ import annotations

import numpy as np

from .config import PrepConfig
from .uav import stretch


class SatMap:
    def __init__(self, paths):
        import rasterio
        paths = [paths] if isinstance(paths, str) else list(paths)
        self.ds = [rasterio.open(p) for p in paths]
        crs = {str(d.crs) for d in self.ds}
        if len(crs) != 1:
            raise ValueError(f"all map files must share one CRS, got {crs}")
        self.crs = self.ds[0].crs
        self.res = min(abs(d.transform.a) for d in self.ds)

    def bounds(self):
        b = [d.bounds for d in self.ds]
        return min(x.left for x in b), min(x.bottom for x in b), max(x.right for x in b), max(x.top for x in b)

    def read_square(self, cx, cy, L, n):
        """n x n grey values of the L-metre square centred on map point (cx, cy), area-averaged. 0 = no data."""
        from rasterio.enums import Resampling
        from rasterio.windows import from_bounds
        out = np.zeros((n, n), np.float32)
        x0, x1, y0, y1 = cx - L / 2, cx + L / 2, cy - L / 2, cy + L / 2
        for d in self.ds:
            b = d.bounds
            if x1 <= b.left or x0 >= b.right or y1 <= b.bottom or y0 >= b.top:
                continue
            w = from_bounds(x0, y0, x1, y1, d.transform)
            inside = x0 >= b.left and x1 <= b.right and y0 >= b.bottom and y1 <= b.top
            try:
                a = d.read(1, window=w, out_shape=(n, n), resampling=Resampling.average, boundless=not inside,
                           fill_value=0).astype(np.float32)
            except Exception as e:      # unreadable block (e.g. a damaged copy of the map): no data here, keep going
                self.read_errors = getattr(self, "read_errors", 0) + 1
                if self.read_errors <= 3:
                    print(f"WARNING: map read failed near ({cx:.0f}, {cy:.0f}) in {d.name}: {str(e)[:120]} "
                          f"-> treated as no data (check the map file is complete)", flush=True)
                continue
            fill = (out == 0) & (a > 0)
            out[fill] = a[fill]
        return out


def cut(smap: SatMap, cx, cy, L, cfg: PrepConfig):
    """(tile float32 [0, 1] out_px x out_px, valid mask, no-data fraction)."""
    raw = smap.read_square(cx, cy, L, cfg.out_px)
    m = raw > 0
    return stretch(raw, m, cfg.stretch_pct), m, float(1 - m.mean())


def centres(smap: SatMap, L, cfg: PrepConfig, search_xy=None, radius_m=5000.0):
    """Tile centres for size L on a grid aligned to multiples of the step (stable across runs)."""
    step = cfg.tile_step_frac * L
    x0, y0, x1, y1 = smap.bounds()
    if search_xy is not None and len(search_xy):
        s = np.asarray(search_xy, float)
        r = radius_m + L / 2
        x0, y0 = max(x0, s[:, 0].min() - r), max(y0, s[:, 1].min() - r)
        x1, y1 = min(x1, s[:, 0].max() + r), min(y1, s[:, 1].max() + r)
    xs = np.arange(np.ceil((x0 + L / 2) / step), np.floor((x1 - L / 2) / step) + 1) * step
    ys = np.arange(np.ceil((y0 + L / 2) / step), np.floor((y1 - L / 2) / step) + 1) * step
    X, Y = np.meshgrid(xs, ys)
    c = np.column_stack([X.ravel(), Y.ravel()])
    if search_xy is not None and len(search_xy):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(np.asarray(search_xy, float)).query(c)
        c = c[d <= radius_m + L / 2]
    return c


def iter_tiles(smap: SatMap, cfg: PrepConfig, search_xy=None, radius_m=5000.0, sizes=None):
    """Yields (size_m, cx, cy, tile, mask) for every kept tile. The embedding step consumes this directly."""
    for L in (sizes or cfg.tile_sizes_m):
        for cx, cy in centres(smap, L, cfg, search_xy, radius_m):
            t, m, nd = cut(smap, cx, cy, L, cfg)
            if nd <= cfg.tile_max_nodata:
                yield float(L), float(cx), float(cy), t, m


def to_map_xy(smap: SatMap, lats, lons):
    from pyproj import Transformer
    tf = Transformer.from_crs("EPSG:4326", smap.crs, always_xy=True)
    x, y = tf.transform(np.asarray(lons, float), np.asarray(lats, float))
    return np.column_stack([x, y])


def main():
    import argparse
    import time
    from pathlib import Path

    import cv2
    import pandas as pd
    ap = argparse.ArgumentParser(description="Count / dump satellite tiles (no embedding yet).")
    ap.add_argument("--map", required=True, help="map GeoTIFF(s), comma separated")
    ap.add_argument("--meta", help="metadata.csv: tile only within --radius of its start positions (lat_sc, lon_sc)")
    ap.add_argument("--radius", type=float, default=5000.0)
    ap.add_argument("--config")
    ap.add_argument("--out", default="tiles_index.csv")
    ap.add_argument("--dump", type=int, default=0, help="also write this many tiles per size as PNG")
    ap.add_argument("--count-only", action="store_true", help="only count tile centres (fast)")
    a = ap.parse_args()
    cfg = PrepConfig.load(a.config)
    smap = SatMap(a.map.split(","))
    sxy = None
    if a.meta:
        d = pd.read_csv(a.meta)
        sxy = np.unique(np.round(to_map_xy(smap, d.lat_sc, d.lon_sc), -1), axis=0)
    rows = []
    for L in cfg.tile_sizes_m:
        c = centres(smap, L, cfg, sxy, a.radius)
        print(f"size {L:5d} m: {len(c):7d} tile centres (step {cfg.tile_step_frac * L:.0f} m)", flush=True)
        if a.count_only:
            continue
        t0, kept = time.time(), 0
        dump = Path(a.out).with_suffix("") / "png"
        for k, (cx, cy) in enumerate(c):
            t, m, nd = cut(smap, cx, cy, L, cfg)
            if nd > cfg.tile_max_nodata:
                continue
            kept += 1
            rows.append(dict(size_m=L, cx=cx, cy=cy, nodata=nd))
            if kept <= a.dump:
                dump.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dump / f"L{L}_{int(cx)}_{int(cy)}.png"), (t * 255).astype(np.uint8))
        print(f"   kept {kept} in {time.time() - t0:.0f} s", flush=True)
    if rows:
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
