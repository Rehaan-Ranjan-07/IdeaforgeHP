# low_alt 1.0.0 (2026-12-04). Ported from p1_pipeline (aquibvishesh @ 4f7a57d) code/geoloc/serve_support.py; unchanged apart from this line.
"""Helpers the per-frame Localizer shares with the batch scripts. Every function here is a VERBATIM copy of the validated batch code
(source named in each docstring), only with its paths passed in instead of read from environment variables, so that serving one frame
cannot drift from the numbers we validated.
"""
import math
import os
import re

import cv2
import numpy as np

PYRAMID_FACTORS = (2, 4, 8, 16, 32, 64)        # GEOLOC_PYR_X2=1 was set in every validated run: the x2 (0.56 m) copy is included
MAP_EXT = (".tif", ".tiff")


# ------------------------------------------------------------------------------------------- map (eval/common.py)
def _date_of_pass(tif):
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
    """Every GeoTIFF under map_dir (folders named 'pyramid' skipped), newest DateOfPass first, then by path (common.map_files)."""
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
    """Where q00_pyramid.py writes a scene's x`factor` shrunk copy (common.pyramid_path)."""
    rel = os.path.relpath(scene_path, map_dir or os.path.dirname(scene_path))
    stem = re.sub(r"[^A-Za-z0-9]+", "_", os.path.splitext(rel)[0]).strip("_")
    return os.path.join(pyramid_dir, f"{stem}_x{factor}.tif")


class PyramidSource:
    """A map scene plus its shrunk copies (common.PyramidSource)."""

    def __init__(self, base, levels):
        self.base = base
        self.levels = levels

    def __getattr__(self, name):
        return getattr(self.base, name)

    def close(self):
        for d in self.levels:
            d.close()


def open_maps(maps, map_dir, pyramid_dir, pyramid=True):
    """The map scenes in priority order as rasterio datasets, wrapped with their pyramid when one exists (common.open_maps)."""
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
    """The working projection: the first scene's own CRS; mixed projections are refused (common.utm)."""
    import rasterio
    crs = []
    for p in maps:
        with rasterio.open(p) as s:
            crs.append(s.crs.to_string())
    if len(set(crs)) != 1:
        raise ValueError(f"map scenes are in different projections: {sorted(set(crs))}")
    return crs[0]


def to_wgs84(e, n, crs):
    """Map metres -> (lat, lon) in WGS84 decimal degrees."""
    from rasterio.warp import transform
    xs, ys = transform(crs, "EPSG:4326", [float(e)], [float(n)])
    return float(ys[0]), float(xs[0])


def to_utm(lat, lon, crs):
    from rasterio.warp import transform
    xs, ys = transform("EPSG:4326", crs, [float(lon)], [float(lat)])
    return float(xs[0]), float(ys[0])


# ------------------------------------------------------------------------------------------- search helpers (eval/q03_eval.py)
def unit(x, chunk=1024):
    """L2-normalise rows into a new float32 array, in row chunks (q03_eval.unit)."""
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
    """Greedy duplicate removal (q03_eval.nms): xy sorted best first; keep a tile only if it is more than `radius` from every kept one."""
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


# ------------------------------------------------------------------------------------------- frame helpers
def north_up(img, mask, bearing):
    """Rotate so image-up points north (eval/q01_queries.north_up). With the new preprocessing the bearing is 0."""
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
    """common.save_frame then common.load_frame: the frame goes through uint8 ((clip*255 + .5) truncated) and back to float32 / 255."""
    return ((np.clip(x, 0, 1) * 255 + 0.5).astype("uint8")).astype(np.float32) / 255.0


def flatfield(grey, mask, frac):
    """E3: the frame with its slow brightness shading removed (eval/q04_vote_cfog.flatfield)."""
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
    """Mean gradient magnitude of the raw frame, the rule's `texture` signal (eval/e1_confidence.texture)."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32)
    lo, hi = np.percentile(img, (1, 99))
    y = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    y = cv2.GaussianBlur(y, (0, 0), 1.0)
    gx, gy = cv2.Sobel(y, cv2.CV_32F, 1, 0), cv2.Sobel(y, cv2.CV_32F, 0, 1)
    return float(np.sqrt(gx * gx + gy * gy).mean())
