"""Geographic helpers: local North/East metres <-> lat/lon / map CRS, and map sampling.

Version 7.0.0 (2026-12-04). Target: Python 3.10, numpy 1.26.4, OpenCV 4.10.0.84, rasterio 1.4.4, pyproj 3.7.1.
Ported from code_v7_fast/code/ppt/maps/geo.py; changed: pixel_size_m() (map pixel size in metres, also for lat/lon maps).

LocalFrame is a tangent frame at a point: (N, E) metres along TRUE north/east. Projected map
grids (e.g. UTM) are rotated from true north by the grid convergence (about 1.3 deg at the
Zenodo site) and scaled slightly; LocalFrame handles both with a local linear map.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from pyproj import CRS, Geod, Transformer

from high_alt.image_proc.photo.rectify import Window

GEOD = Geod(ellps="WGS84")


def utm_epsg(lat: float, lon: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def geodesic_m(lat1, lon1, lat2, lon2):
    _, _, d = GEOD.inv(lon1, lat1, lon2, lat2)
    return d


def pixel_size_m(ds) -> float:
    """Ground size of one raster pixel in metres (high_alt 7.0.0; v7 used abs(transform.a) everywhere).

    Projected CRS in metres (UTM, the tested maps): abs(transform.a), exactly as v7, so nothing changes for those maps.
    Projected CRS in other linear units: abs(transform.a) x the unit's size in metres.
    Geographic CRS (lat/lon degrees, e.g. EPSG:4326 as in the kit's sample map): v7 read the pixel size in degrees as
    metres, which made the base copy 0 x 0 px and every cache-level choice wrong. Here: the geodesic length of one pixel
    step along x and along y at the raster centre, and the LARGER of the two, so a window read through the
    `res x 1.25 <= gsd` rule is never coarser than the window's pixel on either axis.
    """
    a, e = abs(float(ds.transform.a)), abs(float(ds.transform.e))
    crs = ds.crs
    if crs is None or not crs.is_geographic:
        units = crs.linear_units_factor[1] if crs is not None and crs.is_projected else 1.0
        return a if units == 1.0 else a * float(units)
    lon_c, lat_c = ds.transform * (ds.width / 2.0, ds.height / 2.0)
    dx = geodesic_m(lat_c, lon_c, lat_c, lon_c + a)
    dy = geodesic_m(lat_c, lon_c, lat_c + e, lon_c)
    return float(max(dx, dy))


class LocalFrame:
    """Tangent-plane frame at (lat0, lon0), linearised against a projected CRS."""

    def __init__(self, lat0: float, lon0: float, crs=None):
        self.lat0, self.lon0 = float(lat0), float(lon0)
        self.crs = CRS.from_user_input(crs) if crs is not None else CRS.from_epsg(utm_epsg(lat0, lon0))
        self.fwd = Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)
        self.inv = Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True)
        self.xy0 = np.array(self.fwd.transform(self.lon0, self.lat0))
        d = 10.0
        cols = []
        for az in (0.0, 90.0):  # 10 m true north, then 10 m true east
            lon, lat, _ = GEOD.fwd(self.lon0, self.lat0, az, d)
            cols.append((np.array(self.fwd.transform(lon, lat)) - self.xy0) / d)
        self.J = np.column_stack(cols)  # [x; y] = J @ [N; E]
        self.Jinv = np.linalg.inv(self.J)

    @property
    def convergence_deg(self) -> float:
        """Angle from grid north to true north (clockwise positive)."""
        return float(np.degrees(np.arctan2(self.J[0, 0], self.J[1, 0])))

    def ne_to_xy(self, ne) -> np.ndarray:
        ne = np.asarray(ne, float).reshape(-1, 2)
        return self.xy0 + ne @ self.J.T

    def xy_to_ne(self, xy) -> np.ndarray:
        xy = np.asarray(xy, float).reshape(-1, 2)
        return (xy - self.xy0) @ self.Jinv.T

    def latlon_to_ne(self, lat, lon) -> np.ndarray:
        x, y = self.fwd.transform(np.atleast_1d(lon), np.atleast_1d(lat))
        return self.xy_to_ne(np.column_stack([x, y]))

    def ne_to_latlon(self, ne):
        xy = self.ne_to_xy(ne)
        lon, lat = self.inv.transform(xy[:, 0], xy[:, 1])
        return np.asarray(lat), np.asarray(lon)


class MosaicRaster:
    """Several map files (same CRS) used as one seamless map, e.g. the two organiser Cartosat scenes.
    Each window is sampled from every file that covers it; where they overlap, the first file wins."""

    def __init__(self, paths, bands=None, cache_levels=None):
        self.parts = [OrthoRaster(p, bands, (cache_levels or {}).get(str(p))) for p in paths]
        crs = {str(p.crs) for p in self.parts}
        if len(crs) != 1:
            raise ValueError(f"all map files must share one CRS, got {crs}")
        self.crs = self.parts[0].crs
        self.res = min(p.res for p in self.parts)

    def describe(self) -> str:
        return "\n".join(p.describe() for p in self.parts)

    def level_usage(self, reset: bool = True) -> dict:
        """Windows read per map level since the last reset ({"0.56": n, "4.48": m, ...}; observability)."""
        out = {}
        for p in self.parts:
            for k, v in p.level_usage(reset).items():
                out[k] = out.get(k, 0) + v
        return out

    def covers(self, x: float, y: float) -> bool:
        return any(p.ds.bounds.left <= x <= p.ds.bounds.right and p.ds.bounds.bottom <= y <= p.ds.bounds.top
                   for p in self.parts)

    def sample_window(self, frame: "LocalFrame", window: Window, gray: bool = True):
        out, valid = None, None
        ne_c = window.px_to_ne(np.array([[0.0, 0.0], [window.width - 1.0, window.height - 1.0]]))
        corners_ne = np.array([[ne_c[:, 0].max(), ne_c[:, 1].min()], [ne_c[:, 0].min(), ne_c[:, 1].max()]])
        for p in self.parts:
            b = p.ds.bounds
            corners = frame.ne_to_xy(corners_ne)
            if corners[:, 0].max() < b.left or corners[:, 0].min() > b.right or \
               corners[:, 1].max() < b.bottom or corners[:, 1].min() > b.top:
                continue  # this file does not touch the window
            img, v = p.sample_window(frame, window, gray)
            if out is None:
                out, valid = img, v
            else:
                fill = v & ~valid
                out[fill] = img[fill]
                valid |= v
        if out is None:
            out = np.zeros((window.height, window.width), np.uint8)
            valid = np.zeros_like(out, bool)
        return out, valid


def visible_bands(ds, verbose: bool = True) -> list[int]:
    """Bands of an open rasterio dataset to turn into gray. 1-3 bands: all. 4+ bands (e.g. Airbus Pleiades Neo, 6
    bands): red/green/blue by the file's own colour labels, else bands 1-3 (dev Airbus order: R, G, B, NIR, red edge,
    deep blue). Gray from true colour matched the heat frames far better than near-infrared on the dev set (0.648 vs
    0.449), so the choice is checked on a small central sample: a chosen band that correlates poorly with the other two
    (typical of near-infrared / red edge) gives a loud warning."""
    n = ds.count
    if n < 4:
        return list(range(1, n + 1))
    ci = [c.name for c in ds.colorinterp]
    lab = [ci.index(c) + 1 for c in ("red", "green", "blue") if c in ci]
    bands, src = (lab, "red/green/blue labels") if len(lab) == 3 else ([1, 2, 3], "default order, no colour labels")
    try:
        from rasterio.windows import Window as RWindow
        w = min(1024, ds.width, ds.height)
        a = ds.read(window=RWindow((ds.width - w) // 2, (ds.height - w) // 2, w, w)).reshape(n, -1).astype(np.float64)
        ok = (a > 0).all(0)
        if ok.sum() > 1000:
            c = np.corrcoef(a[:, ok])
            worst = min(c[i - 1, j - 1] for i in bands for j in bands if i < j)
            if worst < 0.8:
                print(f"WARNING: {Path(ds.name).name}: gray bands {bands} ({src}) correlate only {worst:.2f} - one may "
                      "be near-infrared / red edge. Check the band order (descriptions: "
                      f"{ds.descriptions}) and pass the right bands.", flush=True)
    except Exception:
        pass
    if verbose:
        print(f"map {Path(ds.name).name}: {n} bands -> gray from bands {bands} ({src})", flush=True)
    return bands


class OrthoRaster:
    """A georeferenced raster (orthomosaic, satellite tile, DEM) read with rasterio.

    Read at full resolution and shrunk on the fly (area average) to the window's pixel size; the file's own overviews are
    switched off (OVERVIEW_LEVEL=NONE), so every map gives the same result whether or not it carries overviews.
    cache_levels (29 Nov 2026, ppt.maps.cache, verified by SHA-256 in open_map): [(res, path), ...] pre-shrunk copies;
    a window is then read from the coarsest copy with res x 1.25 <= the window's pixel (same rule as the decimation)."""

    BIG_WINDOW_PX = 4_000_000   # windows bigger than this (whole-area search) use the clipped read + one affine warp

    def __init__(self, path, bands=None, cache_levels=None):
        import rasterio  # imported here so the core package doesn't need it
        self.ds = rasterio.open(path, OVERVIEW_LEVEL="NONE")
        self.crs = self.ds.crs
        self.bands = bands or (visible_bands(self.ds) if self.ds.count >= 4 else list(range(1, self.ds.count + 1)))
        self.res = pixel_size_m(self.ds)    # metres; v7: abs(transform.a), wrong for lat/lon maps
        self.nodata = self.ds.nodata
        # coarse to fine: [(res, dataset)]; the copies have the map's bands, CRS and (scaled) transform
        self.levels = [(float(r), rasterio.open(p, OVERVIEW_LEVEL="NONE")) for r, p in sorted(cache_levels or [], reverse=True)]
        self._usage = {}

    def level_usage(self, reset: bool = True) -> dict:
        out = dict(self._usage)
        if reset:
            self._usage = {}
        return out

    def _pick(self, gsd: float):
        """(dataset, res) to read a window of pixel size gsd from: the coarsest cached copy that keeps res x 1.25 <= gsd."""
        for r, d in self.levels:
            if r * 1.25 <= gsd:
                return d, r
        return self.ds, self.res

    def describe(self) -> str:
        d = self.ds
        return (f"{d.name}: {d.width}x{d.height} px, {d.count} bands {d.dtypes[0]}, CRS {d.crs}, "
                f"res {d.res}, bounds {tuple(round(b, 2) for b in d.bounds)}, overviews {d.overviews(1)}")

    def read_overview(self, max_px: int = 3000):
        """Whole raster downsampled so the long side is about max_px. Returns (img, affine)."""
        from rasterio.enums import Resampling
        s = max(self.ds.width, self.ds.height) / max_px
        w, h = int(self.ds.width / s), int(self.ds.height / s)
        img = self.ds.read(self.bands, out_shape=(len(self.bands), h, w), resampling=Resampling.average)
        tr = self.ds.transform * self.ds.transform.scale(self.ds.width / w, self.ds.height / h)
        return np.moveaxis(img, 0, -1).squeeze(), tr

    def sample_window(self, frame: LocalFrame, window: Window, gray: bool = True, block: int = 1024):
        """Resample the raster onto a north-up local window (origin = frame origin).

        Returns (img, valid). The read is decimated first (area averaging) to avoid aliasing.
        Window pixel -> (N, E) -> map (x, y) -> raster (col, row) is affine end to end (LocalFrame is linearised,
        the raster transform is affine), so the resampling maps are built from 3 points, one row block at a time
        (no full-size coordinate grids: ~2.5x less memory for big windows; output unchanged up to rounding).
        """
        import cv2
        from rasterio.enums import Resampling
        from rasterio.windows import Window as RWindow

        W, H = window.width, window.height
        ds, res = self._pick(window.gsd)
        key = f"{res:.2f}"
        self._usage[key] = self._usage.get(key, 0) + 1
        inv = ~ds.transform
        xy = frame.ne_to_xy(window.px_to_ne(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])))
        c3, r3 = inv * (xy[:, 0], xy[:, 1])  # fractional raster pixel coords (corner based)
        c3, r3 = np.asarray(c3, float) - 0.5, np.asarray(r3, float) - 0.5  # -> pixel-centre based
        ca, cx, cy = c3[0], c3[1] - c3[0], c3[2] - c3[0]
        ra, rx, ry = r3[0], r3[1] - r3[0], r3[2] - r3[0]
        kx, ky = np.array([0, W - 1, 0, W - 1], float), np.array([0, 0, H - 1, H - 1], float)
        cols_c, rows_c = ca + cx * kx + cy * ky, ra + rx * kx + ry * ky   # extremes are at the corners
        c0, c1 = int(np.floor(cols_c.min())) - 2, int(np.ceil(cols_c.max())) + 3
        r0, r1 = int(np.floor(rows_c.min())) - 2, int(np.ceil(rows_c.max())) + 3
        dec = max(1, int(window.gsd / res / 1.25))
        out_w, out_h = max(1, (c1 - c0) // dec), max(1, (r1 - r0) // dec)
        if W * H > self.BIG_WINDOW_PX:
            # big window: read only the part inside the raster (no slow boundless read), keeping the decimation
            # cells aligned with (c0, r0); the rest stays 0 (= what the boundless read fills in)
            def clip(a0, a1, n):
                b0 = a0 if a0 >= 0 else a0 + ((-a0 + dec - 1) // dec) * dec
                return b0, b0 + max(0, (min(a1, n) - b0) // dec) * dec
            cb0, cb1 = clip(c0, c1, ds.width)
            rb0, rb1 = clip(r0, r1, ds.height)
            data = np.zeros((len(self.bands), out_h, out_w), ds.dtypes[0])
            if cb1 > cb0 and rb1 > rb0:
                part = ds.read(self.bands, window=RWindow(cb0, rb0, cb1 - cb0, rb1 - rb0),
                                    out_shape=(len(self.bands), (rb1 - rb0) // dec, (cb1 - cb0) // dec),
                                    resampling=Resampling.average)
                oy, ox = (rb0 - r0) // dec, (cb0 - c0) // dec
                hh, ww = min(part.shape[1], out_h - oy), min(part.shape[2], out_w - ox)
                data[:, oy:oy + hh, ox:ox + ww] = part[:, :hh, :ww]
        else:
            data = ds.read(self.bands, window=RWindow(c0, r0, c1 - c0, r1 - r0), boundless=True,
                                fill_value=0, out_shape=(len(self.bands), out_h, out_w),
                                resampling=Resampling.average)
        img = np.moveaxis(data, 0, -1)
        sx, sy = out_w / (c1 - c0), out_h / (r1 - r0)
        if W * H > self.BIG_WINDOW_PX:
            sx = sy = 1.0 / dec                  # the clipped read above uses exact dec x dec cells
        if gray and img.ndim == 3 and img.shape[2] >= 3:
            img = cv2.cvtColor(np.ascontiguousarray(img[..., :3]), cv2.COLOR_RGB2GRAY)
        else:
            img = img.squeeze()
        valid_src = ((img > 0) if img.ndim == 2 else (img.max(-1) > 0)).astype(np.uint8)
        img = np.ascontiguousarray(img)
        if W * H > self.BIG_WINDOW_PX:  # big windows (whole-area search): one affine warp, ~40x faster
            M = np.array([[sx * cx, sx * cy, sx * (ca - c0 + 0.5) - 0.5],
                          [sy * rx, sy * ry, sy * (ra - r0 + 0.5) - 0.5]])
            out = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
            valid = cv2.warpAffine(valid_src, M, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                   borderValue=0).astype(bool)
            return out, valid
        out = np.zeros((H, W) + img.shape[2:], img.dtype)
        valid = np.zeros((H, W), bool)
        xs = np.arange(W, dtype=float)[None, :]
        for y0 in range(0, H, block):
            ys = np.arange(y0, min(H, y0 + block), dtype=float)[:, None]
            mx = (((ca + cx * xs + cy * ys) - c0 + 0.5) * sx - 0.5).astype(np.float32)
            my = (((ra + rx * xs + ry * ys) - r0 + 0.5) * sy - 0.5).astype(np.float32)
            out[y0:y0 + len(ys)] = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderValue=0)
            valid[y0:y0 + len(ys)] = cv2.remap(valid_src, mx, my, cv2.INTER_NEAREST, borderValue=0).astype(bool)
        return out, valid


def open_map(paths, cache: bool = False):
    """One or more georeferenced map files read as ONE seamless map. A single multi-band image (e.g.
    Airbus Pleiades Neo, 6 bands) is turned into gray from its red/green/blue bands (visible_bands).
    cache=False: full resolution, shrunk on the fly (OrthoRaster). cache=True: every map file must have a hashed
    map cache (ppt.maps.cache); it is verified by SHA-256 here and raises CacheError on any mismatch."""
    paths = [str(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)]
    levels = {}
    if cache:
        from high_alt.map_prep.cache import verify
        levels = {p: verify(p) for p in paths}
    if len(paths) > 1:
        return MosaicRaster(paths, cache_levels=levels)
    return OrthoRaster(paths[0], cache_levels=levels.get(paths[0]))   # bands: visible_bands (colour labels, checked)
