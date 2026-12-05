"""Ground height from public elevation tiles (e.g. Copernicus GLO-30, EPSG:4326 GeoTIFFs)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class DEM:
    def __init__(self, paths):
        import rasterio
        self.tiles = []
        for p in paths:
            ds = rasterio.open(p)
            # heights are looked up by lon/lat below: a projected file (e.g. a map copy in UTM metres) or a multi-band
            # image would give silent nonsense -> skip it loudly
            if ds.count != 1 or ds.crs is None or not ds.crs.is_geographic:
                print(f"WARNING: skipping {Path(p).name} in the DEM folder ({ds.count} bands, {ds.dtypes[0]}, "
                      f"CRS {ds.crs}): expected a single-band lat/lon elevation tile (e.g. Copernicus GLO-30)", flush=True)
                continue
            self.tiles.append((ds.bounds, ds.read(1).astype(np.float32), ~ds.transform, ds.nodata))
        if paths and not self.tiles:
            raise ValueError("no elevation tiles found (expected single-band height GeoTIFFs, e.g. Copernicus GLO-30)")

    @staticmethod
    def from_folder(folder, pattern="*.tif"):
        return DEM(sorted(Path(folder).glob(pattern)))

    def height(self, lat, lon) -> np.ndarray:
        """Bilinear ground height (metres above sea level); NaN outside the tiles."""
        lat = np.atleast_1d(np.asarray(lat, float))
        lon = np.atleast_1d(np.asarray(lon, float))
        out = np.full(lat.shape, np.nan)
        for b, z, inv, nodata in self.tiles:
            m = (lon >= b.left) & (lon < b.right) & (lat > b.bottom) & (lat <= b.top)
            if not m.any():
                continue
            c, r = inv * (lon[m], lat[m])
            c, r = np.asarray(c) - 0.5, np.asarray(r) - 0.5
            c0 = np.clip(np.floor(c).astype(int), 0, z.shape[1] - 2)
            r0 = np.clip(np.floor(r).astype(int), 0, z.shape[0] - 2)
            fc, fr = np.clip(c - c0, 0, 1), np.clip(r - r0, 0, 1)
            corners = (z[r0, c0], z[r0, c0 + 1], z[r0 + 1, c0], z[r0 + 1, c0 + 1])
            v = (corners[0] * (1 - fc) * (1 - fr) + corners[1] * fc * (1 - fr)
                 + corners[2] * (1 - fc) * fr + corners[3] * fc * fr)
            if nodata is not None:
                # check the 4 corners, not the blend: one no-data corner (e.g. -32767) mixed with real heights gives a
                # value that is neither, and the old check on the blended value let it through as a real height
                bad = np.zeros(v.shape, bool)
                for cz in corners:
                    bad |= np.isclose(cz, nodata) | ~np.isfinite(cz)
                v = np.where(bad, np.nan, v)
            out[m] = v
        return out
