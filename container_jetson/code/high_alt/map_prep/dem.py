"""Read ground height from public elevation tiles (for example Copernicus GLO-30, EPSG:4326 GeoTIFFs)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class DEM:
    """Hold single-band geographic elevation tiles in memory and interpolate heights from them."""

    def __init__(self, paths):
        import rasterio
        self.tiles = []
        for p in paths:
            ds = rasterio.open(p)
            # Heights are looked up by lon/lat; a projected or multi-band file would give wrong heights silently,
            # so it is skipped with a warning.
            if ds.count != 1 or ds.crs is None or not ds.crs.is_geographic:
                print(f"WARNING: skipping {Path(p).name} in the DEM folder ({ds.count} bands, {ds.dtypes[0]}, "
                      f"CRS {ds.crs}): expected a single-band lat/lon elevation tile (e.g. Copernicus GLO-30)", flush=True)
                continue
            self.tiles.append((ds.bounds, ds.read(1).astype(np.float32), ~ds.transform, ds.nodata))
        if paths and not self.tiles:
            raise ValueError("no elevation tiles found (expected single-band height GeoTIFFs, e.g. Copernicus GLO-30)")

    @staticmethod
    def from_folder(folder, pattern="*.tif"):
        """Load every file in `folder` that matches `pattern`, in sorted order."""
        return DEM(sorted(Path(folder).glob(pattern)))

    def height(self, lat, lon) -> np.ndarray:
        """Return the bilinear ground height (metres above sea level); NaN outside the tiles."""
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
            v = (z[r0, c0] * (1 - fc) * (1 - fr) + z[r0, c0 + 1] * fc * (1 - fr)
                 + z[r0 + 1, c0] * (1 - fc) * fr + z[r0 + 1, c0 + 1] * fc * fr)
            if nodata is not None:
                v = np.where(np.isclose(v, nodata), np.nan, v)
            out[m] = v
        return out
