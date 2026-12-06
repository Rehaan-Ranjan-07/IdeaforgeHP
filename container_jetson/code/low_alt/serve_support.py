"""Helpers shared by the per-frame Localizer and the batch scripts.

The functions are verbatim copies of the validated batch code (each docstring names its source), with paths
passed in instead of read from the environment, so serving cannot drift from the validated numbers.
"""
import math
import os
import re

import cv2
import numpy as np

PYRAMID_FACTORS = (2, 4, 8, 16, 32, 64)        # Includes the x2 (0.56 m) copy, as every validated run (GEOLOC_PYR_X2=1).
MAP_EXT = (".tif", ".tiff")


def _date_of_pass(tif):
    """Return DateOfPass from BAND_META.txt next to a scene as (year, month, day), or None (common._date_of_pass)."""
    meta = os.path.join(os.path.dirname(tif), "BAND_META.txt")
    try:
        with open(meta, encoding="utf-8", errors="ignore") as fh:
            m = re.search(r"^DateOfPass=(\d{1,2})-([A-Za-z]{3})-(\d{4})", fh.read(), re.M)
    except OSError:
        return None
    if not m:
        return None
    months = "jan feb mar apr may jun jul aug sep oct nov dec".split()
    return int(m.group(3)), months.index(m.group(2).lower()) + 1, int(m.group(1))


def map_files(map_dir):
    """Return the GeoTIFFs under map_dir (skipping 'pyramid' folders), newest DateOfPass first, then by path
    (common.map_files)."""
    found = []
    for dirpath, dirnames, names in os.walk(map_dir):
        dirnames.sort()
        dirnames[:] = [d for d in dirnames if d != "pyramid"]
        for name in sorted(names):
            if name.lower().endswith(MAP_EXT):
                found.append(os.path.join(dirpath, name))
    dated = [(_date_of_pass(p), p) for p in found]
    newest_first = sorted(dated, key=lambda dp: (-(dp[0][0] * 10000 + dp[0][1] * 100 + dp[0][2]) if dp[0] else 0, dp[1]))
    return [p for _, p in newest_first]


def pyramid_path(scene_path, factor, map_dir, pyramid_dir):
    """Return the path of a scene's x`factor` shrunk copy (common.pyramid_path)."""
    rel = os.path.relpath(scene_path, map_dir or os.path.dirname(scene_path))
    stem = re.sub(r"[^A-Za-z0-9]+", "_", os.path.splitext(rel)[0]).strip("_")
    return os.path.join(pyramid_dir, f"{stem}_x{factor}.tif")


class PyramidSource:
    """A map scene plus its shrunk copies; attributes fall through to the base dataset (common.PyramidSource)."""

    def __init__(self, base, levels):
        self.base = base
        self.levels = levels

    def __getattr__(self, name):
        return getattr(self.base, name)

    def close(self):
        for d in self.levels:
            d.close()


def open_maps(maps, map_dir, pyramid_dir, pyramid=True):
    """Return the scenes in priority order as rasterio datasets, with their pyramid if present (common.open_maps)."""
    import rasterio
    out = []
    for p in maps:
        base = rasterio.open(p)
        lv = [base]
        if pyramid:
            for f in PYRAMID_FACTORS:
                q = pyramid_path(p, f, map_dir, pyramid_dir)
                if os.path.exists(q) and os.path.exists(q + ".done"):
                    lv.append(rasterio.open(q))
        out.append(PyramidSource(base, lv) if len(lv) > 1 else base)
    return out


def map_crs(maps):
    """Return the CRS shared by all scenes; mixed projections raise ValueError (common.utm)."""
    import rasterio
    crs = []
    for p in maps:
        with rasterio.open(p) as s:
            crs.append(s.crs.to_string())
    if len(set(crs)) != 1:
        raise ValueError(f"map scenes are in different projections: {sorted(set(crs))}")
    return crs[0]


def to_wgs84(e, n, crs):
    """Convert map metres (e, n) to WGS84 (lat, lon) in degrees."""
    from rasterio.warp import transform
    xs, ys = transform(crs, "EPSG:4326", [float(e)], [float(n)])
    return float(ys[0]), float(xs[0])


def to_utm(lat, lon, crs):
    """Convert WGS84 (lat, lon) in degrees to map metres (e, n)."""
    from rasterio.warp import transform
    xs, ys = transform("EPSG:4326", crs, [float(lon)], [float(lat)])
    return float(xs[0]), float(ys[0])


def unit(x, chunk=1024):
    """Return the rows L2-normalised in a new float32 array, processed in chunks (q03_eval.unit)."""
    x = np.asarray(x)
    if x.ndim < 2:
        x = np.asarray(x, np.float32)
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    out = np.empty(x.shape, np.float32)
    for i in range(0, len(x), chunk):
        part = np.array(x[i:i + chunk], np.float32)
        part /= np.maximum(np.linalg.norm(part, axis=-1, keepdims=True), 1e-12)
        out[i:i + chunk] = part
    return out


def nms(xy, radius, k=None):
    """Greedy NMS (q03_eval.nms): with xy sorted best first, keep a tile only if it lies more than `radius` from every
    kept one; return the kept indices."""
    alive = np.ones(len(xy), bool)
    keep = []
    for i in range(len(xy)):
        if not alive[i]:
            continue
        keep.append(i)
        if k is not None and len(keep) == k:
            break
        alive &= np.hypot(xy[:, 0] - xy[i, 0], xy[:, 1] - xy[i, 1]) > radius
    return np.array(keep, int)


def north_up(img, mask, bearing):
    """Rotate image and mask so that image-up points north (eval/q01_queries.north_up)."""
    h, w = img.shape
    c = ((w - 1) / 2, (h - 1) / 2)
    M = cv2.getRotationMatrix2D(c, -bearing, 1.0)
    r = cv2.warpAffine(img.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    m = cv2.warpAffine(mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    inv = cv2.invertAffineTransform(M)
    sx, sy = inv @ np.array([c[0], c[1] - 100.0, 1.0])
    up = (bearing + math.degrees(math.atan2(sx - c[0], -(sy - c[1])))) % 360
    assert min(up, 360 - up) < 0.5, f"north-up check failed: up -> {up:.2f} deg"
    return r, m


def quantize8(x):
    """Round-trip through uint8 ((clip x 255 + 0.5) truncated) and back to float32 / 255 (common.save_frame/load_frame)."""
    return ((np.clip(x, 0, 1) * 255 + 0.5).astype("uint8")).astype(np.float32) / 255.0


def flatfield(grey, mask, frac):
    """Remove slow brightness shading inside the mask and stretch to [0, 1] (eval/q04_vote_cfog.flatfield)."""
    m = mask.astype(np.float32)
    sigma = frac * grey.shape[1]
    num = cv2.GaussianBlur(grey.astype(np.float32) * m, (0, 0), sigma)
    den = cv2.GaussianBlur(m, (0, 0), sigma)
    corr = grey.astype(np.float32) - num / np.maximum(den, 1e-3)
    v = corr[mask] if mask.any() else corr.ravel()
    lo, hi = np.percentile(v, (1, 99))
    out = np.clip((corr - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    out[~mask] = float(np.median(out[mask])) if mask.any() else 0.5
    return out


def texture(path):
    """Return the mean gradient magnitude of the raw frame, the rule's `texture` signal (eval/e1_confidence.texture)."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32)
    lo, hi = np.percentile(img, (1, 99))
    y = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    y = cv2.GaussianBlur(y, (0, 0), 1.0)
    gx, gy = cv2.Sobel(y, cv2.CV_32F, 1, 0), cv2.Sobel(y, cv2.CV_32F, 0, 1)
    return float(np.sqrt(gx * gx + gy * gy).mean())
