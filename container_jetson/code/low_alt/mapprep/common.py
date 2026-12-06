"""Shared paths, map helpers and the metadata adapter of the mapprep scripts (from the SAMF evaluation).

Data, map and weights are not in git; they are configured through environment variables.
Two metadata layouts are supported: SPEC (SAMF_EVAL_META set) or the older mideval layout
(in_dev/ under SAMF_EVAL_DATA). Ground truth is read only by truth(), for scoring.

Environment variables:
  SAMF_EVAL_META            SPEC metadata.csv (unset: old in_dev layout)
  SAMF_EVAL_IMAGES          folder of the UAV images
  SAMF_EVAL_MAP_DIR         folder of map GeoTIFFs (any depth), ordered newest DateOfPass first
  SAMF_EVAL_MODELS          folder with samf_best_model.pth, tad_x2_epoch13.pth
  SAMF_EVAL_OUT             output folder
  SAMF_EVAL_N_LEVELS        tile levels from 160 m up, x1.41 apart (default 6 = up to 905 m)
  SAMF_EVAL_RADIUS_M        search radius around the search centre (default 5000)
  SAMF_EVAL_LIMIT           only the first N frames by filename (0 = all)
  SAMF_EVAL_PRIOR_OFFSET_M  random search-centre offset up to this many metres (default 0)
  SAMF_EVAL_PRIOR_SEED      seed for that offset (default 0)
  SAMF_EVAL_PYRAMID_DIR     where q00_pyramid.py writes shrunk map copies (default <OUT>/pyramid)
"""
import csv
import hashlib
import json
import math
import os
import re
import sys

REPO_CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")   # code/
if REPO_CODE not in sys.path:
    sys.path.insert(0, REPO_CODE)

DATA = os.environ.get("SAMF_EVAL_DATA", "<set SAMF_EVAL_DATA>")
META = os.environ.get("SAMF_EVAL_META", "")
IMAGES = os.environ.get("SAMF_EVAL_IMAGES", "<set SAMF_EVAL_IMAGES>")
MAP_DIR = os.environ.get("SAMF_EVAL_MAP_DIR", "")
MODELS = os.environ.get("SAMF_EVAL_MODELS", "<set SAMF_EVAL_MODELS>")
OUT = os.environ.get("SAMF_EVAL_OUT", os.path.join(REPO_CODE, "outputs"))
os.makedirs(OUT, exist_ok=True)
RADIUS_M = float(os.environ.get("SAMF_EVAL_RADIUS_M", "5000"))
N_LEVELS = int(os.environ.get("SAMF_EVAL_N_LEVELS", "6"))
LIMIT = int(os.environ.get("SAMF_EVAL_LIMIT", "0"))
PRIOR_OFFSET_M = float(os.environ.get("SAMF_EVAL_PRIOR_OFFSET_M", "0"))
PRIOR_SEED = int(os.environ.get("SAMF_EVAL_PRIOR_SEED", "0"))

# Reporting bands, metres above take-off.
ALT_BINS = [(100, 250), (250, 500), (500, 1000), (1000, 1500), (1500, 3100)]

MAP_EXT = (".tif", ".tiff")


def _date_of_pass(tif):
    """DateOfPass from BAND_META.txt next to a scene as (year, month, day), or None."""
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
    """Return the GeoTIFFs under map_dir, newest DateOfPass first, then by path; where scenes overlap, the first wins."""
    found = []
    for dirpath, dirnames, names in os.walk(map_dir):
        dirnames.sort()
        dirnames[:] = [d for d in dirnames if d != "pyramid"]
        for name in sorted(names):
            if name.lower().endswith(MAP_EXT):
                found.append(os.path.join(dirpath, name))
    dated = [(_date_of_pass(p), p) for p in found]
    newest_first = sorted(dated, key=lambda dp: (-(dp[0][0] * 10000 + dp[0][1] * 100 + dp[0][2]) if dp[0] else 0,
                                                 dp[1]))
    return [p for _, p in newest_first]


if MAP_DIR:
    MAPS = map_files(MAP_DIR)
    if not MAPS:
        raise FileNotFoundError(f"no GeoTIFF under SAMF_EVAL_MAP_DIR={MAP_DIR}")
else:
    # Old dev-set layout (931 first); code/preprocess always sets SAMF_EVAL_MAP_DIR.
    MAPS = [f"{DATA}/map/268234931/BAND.tif", f"{DATA}/map/268234921/BAND.tif"]

_UTM = []


def utm():
    """Return the CRS shared by all scenes (cached); mixed projections raise ValueError."""
    if not _UTM:
        import rasterio
        crs = []
        for p in MAPS:
            with rasterio.open(p) as s:
                crs.append(s.crs.to_string())
        if len(set(crs)) != 1:
            raise ValueError(f"map scenes are in different projections: {sorted(set(crs))}")
        _UTM.append(crs[0])
    return _UTM[0]


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _spec_rows():
    with open(META, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _limit(names):
    names = sorted(names)
    return set(names[:LIMIT]) if LIMIT else set(names)


def rows():
    """Return the metadata rows with SPEC column names, sorted by filename, without position columns."""
    out = []
    if META:
        for r in _spec_rows():
            d = dict(filename=r["filename"])
            for k in ("alt", "yaw", "pitch", "roll", "cam_fx", "cam_fy", "cam_cx", "cam_cy",
                      "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2"):
                d[k] = _num(r.get(k)) or 0.0
            t = _num(r.get("alt_takeoff_pt_dem"))   # NaN (not 0) when missing.
            d["alt_takeoff_pt_dem"] = float("nan") if t is None else t
            out.append(d)
    else:
        with open(f"{DATA}/in_dev/camera.json") as fh:
            cam = json.load(fh)
        k1, k2, p1, p2, k3 = cam["dist"]   # OpenCV order.
        with open(f"{DATA}/in_dev/metadata.csv", newline="") as fh:
            for r in csv.DictReader(fh):
                out.append(dict(
                    filename=r["image"], alt=float(r["altitude_m"]),
                    yaw=float(r["yaw_deg"]), pitch=float(r["pitch_deg"]), roll=float(r["roll_deg"]),
                    cam_fx=cam["fx"], cam_fy=cam["fy"], cam_cx=cam["cx"], cam_cy=cam["cy"],
                    cam_k1=k1, cam_k2=k2, cam_k3=k3, cam_p1=p1, cam_p2=p2,
                ))
    keep = _limit([r["filename"] for r in out])
    return sorted([r for r in out if r["filename"] in keep], key=lambda r: r["filename"])


def _offset(name, lat, lon):
    """Return (lat, lon) shifted by a deterministic offset per (seed, filename), up to PRIOR_OFFSET_M, uniform on the disc."""
    if PRIOR_OFFSET_M <= 0:
        return lat, lon
    h = hashlib.sha256(f"{PRIOR_SEED}:{name}".encode()).digest()
    u1 = int.from_bytes(h[:8], "big") / 2 ** 64
    u2 = int.from_bytes(h[8:16], "big") / 2 ** 64
    r, a = PRIOR_OFFSET_M * math.sqrt(u1), 2 * math.pi * u2
    from low_alt.camera import offset_to_latlon
    return offset_to_latlon(lat, lon, r * math.cos(a), r * math.sin(a))


def priors():
    """Return {filename: (lat, lon)} search centres: lat_sc/lon_sc (SPEC) or prior_lat/prior_lon (in_dev)."""
    if META:
        p = {r["filename"]: (float(r["lat_sc"]), float(r["lon_sc"])) for r in _spec_rows()}
    else:
        with open(f"{DATA}/in_dev/metadata.csv", newline="") as fh:
            p = {r["image"]: (float(r["prior_lat"]), float(r["prior_lon"])) for r in csv.DictReader(fh)}
    return {n: _offset(n, *ll) for n, ll in p.items()}


def truth():
    """Return {filename: (lat, lon)} UAV GPS positions; used for scoring only."""
    if META:
        return {r["filename"]: (float(r["lat_gtruth"]), float(r["lon_gtruth"])) for r in _spec_rows()}
    with open(f"{DATA}/in_dev/truth.csv", newline="") as fh:
        return {r["image"]: (float(r["lat"]), float(r["lon"])) for r in csv.DictReader(fh)}


def to_utm(lats, lons):
    """Convert WGS84 coordinates to the map's projected metres, as an (N, 2) array."""
    from rasterio.warp import transform
    xs, ys = transform("EPSG:4326", utm(), list(lons), list(lats))
    import numpy as np
    return np.stack([xs, ys], axis=1)


GRID_NORTH = os.environ.get("GEOLOC_GRID_NORTH") == "1"   # Off by default.


def grid_correction(lat, lon):
    """Return (alpha_deg, k) of the map projection at (lat, lon).

    alpha is the meridian convergence (a true-north bearing b is grid bearing b + alpha);
    k is the point scale, in map metres per WGS84 ground metre."""
    import numpy as np
    d = 1e-4
    xy = to_utm([lat, lat + d], [lon, lon])
    de, dn = xy[1] - xy[0]
    alpha = math.degrees(math.atan2(de, dn))
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    s = math.sin(math.radians(lat))
    m = a * (1 - e2) / (1 - e2 * s * s) ** 1.5   # Meridian radius of curvature.
    return alpha, float(np.hypot(de, dn)) / (m * math.radians(d))


AGL = os.environ.get("GEOLOC_AGL") == "1"   # Off by default.
DEM_DIR = os.environ.get("GEOLOC_DEM_DIR", "")   # Copernicus GLO-30 GeoTIFF tiles.
_DEM = []


def dem_height(lat, lon):
    """Return the DEM ground height (m) at (lat, lon), bilinear over the four nearest posts; NaN outside the tiles."""
    import numpy as np
    import rasterio
    from rasterio.windows import Window
    if not _DEM:
        _DEM.extend(rasterio.open(os.path.join(DEM_DIR, f)) for f in sorted(os.listdir(DEM_DIR)) if f.lower().endswith(".tif"))
    for t in _DEM:
        b = t.bounds
        if b.left <= lon < b.right and b.bottom <= lat < b.top:
            c, r = ~t.transform * (lon, lat)
            c0, r0 = int(math.floor(c - 0.5)), int(math.floor(r - 0.5))
            c0, r0 = min(max(c0, 0), t.width - 2), min(max(r0, 0), t.height - 2)
            z = t.read(1, window=Window(c0, r0, 2, 2)).astype(float)
            fx, fy = min(max(c - 0.5 - c0, 0.0), 1.0), min(max(r - 0.5 - r0, 0.0), 1.0)
            return float(z[0, 0] * (1 - fx) * (1 - fy) + z[0, 1] * fx * (1 - fy) + z[1, 0] * (1 - fx) * fy + z[1, 1] * fx * fy)
    return float("nan")


def alt_bins(rs, key="alt"):
    """Return [(label, rows)] for the ALT_BINS that contain rows."""
    out = []
    for lo, hi in ALT_BINS:
        sel = [r for r in rs if lo <= r[key] < hi]
        if sel:
            out.append((f"alt_{lo}-{hi}", sel))
    return out


# One pyramid per map, shareable between runs.
PYRAMID_DIR = os.environ.get("SAMF_EVAL_PYRAMID_DIR", os.path.join(OUT, "pyramid"))
# GEOLOC_PYR_X2=1 adds a x2 (0.56 m) copy for the fine windows of low-altitude frames.
PYRAMID_FACTORS = ((2,) if os.environ.get("GEOLOC_PYR_X2") == "1" else ()) + (4, 8, 16, 32, 64)


def pyramid_path(scene_path, factor):
    """Return the path where q00_pyramid.py writes a scene's x`factor` shrunk copy."""
    rel = os.path.relpath(scene_path, MAP_DIR or os.path.dirname(scene_path))
    stem = re.sub(r"[^A-Za-z0-9]+", "_", os.path.splitext(rel)[0]).strip("_")
    return os.path.join(PYRAMID_DIR, f"{stem}_x{factor}.tif")


class PyramidSource:
    """A scene plus its shrunk copies; attributes fall through to the base dataset.

    low_alt.cfog.read_box reads from the coarsest level that is still fine enough for the window."""

    def __init__(self, base, levels):
        self.base = base
        self.levels = levels   # Finest first.

    def __getattr__(self, name):
        return getattr(self.base, name)

    def close(self):
        for d in self.levels:
            d.close()


def open_maps(pyramid=True):
    """Return the map scenes in priority order, each wrapped with its pyramid when one is built."""
    import rasterio
    out = []
    for p in MAPS:
        base = rasterio.open(p)
        lv = [base]
        if pyramid:
            for f in PYRAMID_FACTORS:
                q = pyramid_path(p, f)
                if os.path.exists(q) and os.path.exists(q + ".done"):
                    lv.append(rasterio.open(q))
        out.append(PyramidSource(base, lv) if len(lv) > 1 else base)
    return out


def frames_dir(sfx=""):
    """Return (and create) the folder of the north-up frames the queries were cut from."""
    d = os.path.join(OUT, f"frames{sfx}")
    os.makedirs(d, exist_ok=True)
    return d


def save_frame(sfx, filename, grey, mask, gsd_m, grey_match=None):
    """Store a frame as 8-bit. grey: north-up frame in [0, 1] (no-data filled with the mean); mask: True on real
    ground; gsd_m: metres per pixel; grey_match: optional enhanced copy for CFOG / X3 (PREP v2)."""
    import numpy as np
    stem = os.path.splitext(filename)[0]
    extra = {}
    if grey_match is not None:
        extra["grey_match"] = (np.clip(grey_match, 0, 1) * 255 + 0.5).astype("uint8")
    np.savez_compressed(os.path.join(frames_dir(sfx), f"{stem}.npz"),
                        grey=(np.clip(grey, 0, 1) * 255 + 0.5).astype("uint8"),
                        mask=np.asarray(mask, bool), gsd_m=float(gsd_m), **extra)


def load_frame(sfx, filename):
    """Return (grey float32 [0, 1], mask bool, gsd_m) as written by save_frame."""
    import numpy as np
    stem = os.path.splitext(filename)[0]
    z = np.load(os.path.join(OUT, f"frames{sfx}", f"{stem}.npz"))
    return z["grey"].astype(np.float32) / 255.0, z["mask"], float(z["gsd_m"])


def load_frame_match(sfx, filename):
    """Return `grey_match` if save_frame wrote one, else `grey`, as float32 [0, 1]."""
    import numpy as np
    stem = os.path.splitext(filename)[0]
    z = np.load(os.path.join(OUT, f"frames{sfx}", f"{stem}.npz"))
    key = "grey_match" if "grey_match" in z.files else "grey"
    return z[key].astype(np.float32) / 255.0
