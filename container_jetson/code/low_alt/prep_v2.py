# low_alt 1.0.0 (2026-12-04). Ported from p1_pipeline (aquibvishesh @ 4f7a57d) code/geoloc/prep_v2.py; changed: geoloc -> low_alt in comments only.
"""PREP v2: the "new advanced preprocessing" as a drop-in for the UAV-frame step of q01b_queries_direct.py.

Off by default. With GEOLOC_PREP unset (or "v1") nothing here runs and the pipeline is byte-identical to the
frozen +0.570 one. See docs/PREP_V2.md for the design and the experiment ladder.

What it replaces: q01b's `nadir_crop` (M1 lens fit -> M2 tilt -> M3 nadir.py -> M4 offset). Everything after it
(north_up, to_samf_px, SAMF / Config A embedding, frames_direct, q04, X3) is unchanged and sees the same contract:

    tile    320 x 320 float, north-up ground at `footprint_m / 320` m/px, 0 where there is no ground
    valid   320 x 320 bool
    geo     offset_n_m / offset_e_m (tile centre minus drone, metres), bearing, tilt, footprint_m, crop_px

The chain (each switch is independent, all env vars):

    GEOLOC_PREP=v2                 turn this module on
    GEOLOC_PREP_THERMAL=1          ThermalPrep on the raw frame first (devignette + destripe + Restormer).
                                   This is the family the +0.570 README rejected as TP1: an ablation, not a default.
    GEOLOC_PREP_MADCOW=1           MaDCoW "rect" warp (maps kept in memory) before the ortho. Off: the raw frame is
                                   orthorectified directly with the full calibrated lens model (K, k1 k2 k3 p1 p2,
                                   fx != fy), which is the cheap geometry-only step.
    GEOLOC_PREP_WALLIS=off|match|both
                                   adaptive Wallis contrast. "match": only the frame CFOG / X3 see (the retrieval
                                   and vote frame keeps the stretch look SAMF and Config A were trained on).
                                   "both": the retrieval frame as well. Default off.
    GEOLOC_PREP_THERMAL_DIR / GEOLOC_PREP_THERMAL_CKPT
                                   where ThermalPrep's files live (default: the vendored thermal/ folder; the
                                   100 MB restormer_thermal_merged.pth is NOT vendored and must be supplied).

    GEOLOC_PREP_DEM=<tif or folder>
                                   DEM height gate (DEM 2's `DemBlock.heights`, height only, single pass): the
                                   height above ground used for the geometry becomes h = alt - w * dz, with
                                   dz = DEM(search centre) - take-off height and w the block's fixed gate
                                   (0 below 400 m, ramp to 1 at 800 m, plus a terrain override at |dz| >= 12 m).
                                   Scoring keeps the original alt. Needs `alt_takeoff_pt_dem` in the metadata.
    GEOLOC_PREP_DEM_TYPE=dsm|dtm   the DEM's error budget class (default dsm = Copernicus GLO-30)

Geometry only, no pixel-value change, is the default of v2: `GEOLOC_PREP=v2` alone = full-calibration ortho.

Not wired (deliberately, see PREP_V2.md): DEM's per-cell terrain ortho, a two-pass anchor. The DEM is read at the
SEARCH CENTRE (lat_sc / lon_sc via common.priors(), up to 5 km from the drone), never at the truth.
Nothing here reads lat_gtruth / lon_gtruth.

cv2, torch, rasterio are imported inside functions (see low_alt/__init__.py).
"""
import importlib.util
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NEWPREP = os.path.join(HERE, "third_party", "newprep")

CROP_PX = 320            # the old frame: nadir.py's tile was always 320 x 320
MIN_VALID = 0.05         # as uav_query.make_query: a tile that is mostly no-data is an error
# nad.invert_map accepts a sensor pixel only if the map's round trip lands within this many pixels. Its default, 0.01,
# is below what cv2.remap's fixed-point interpolation reaches in this environment (OpenCV 4.10): measured round-trip
# residual median 0.015 px, p99 0.03 px, on the REFERENCE package's own saved maps as well as on ours, so only 25 % of
# the sensor passed and the ortho came out 1 % valid. 0.05 px accepts 98 %; it is about 2.5 cm of ground at the lowest
# altitude here (0.5 m per pixel at 100 m), far below the scoring tolerance.
INVERT_TOL_PX = 0.05


def _env(name, default, allowed):
    v = os.environ.get(name, default)
    if v not in allowed:
        raise ValueError(f"{name}={v!r}: expected one of {allowed}")
    return v


PREP = _env("GEOLOC_PREP", "v1", ("v1", "v2"))
ON = PREP == "v2"
THERMAL = _env("GEOLOC_PREP_THERMAL", "0", ("0", "1")) == "1"
MADCOW = _env("GEOLOC_PREP_MADCOW", "0", ("0", "1")) == "1"
WALLIS = _env("GEOLOC_PREP_WALLIS", "off", ("off", "match", "both"))
DEM = os.environ.get("GEOLOC_PREP_DEM", "")                    # GeoTIFF or folder of them; "" = off
DEM_TYPE = _env("GEOLOC_PREP_DEM_TYPE", "dsm", ("dsm", "dtm"))
DEM_ON = bool(DEM)
CACHE = os.environ.get("GEOLOC_PREP_CACHE", "")                # optional on-disk cache of the preprocessed frames (see nadir_crop_v2)
H_FLOOR_M = 10.0         # the repo's G2 safety floor: a gated height is never below this

# Misconfiguration must fail loudly, never silently run the old pipeline or double-apply a step.
if not ON and (THERMAL or MADCOW or WALLIS != "off" or DEM_ON):
    raise ValueError("GEOLOC_PREP_THERMAL / _MADCOW / _WALLIS / _DEM are set but GEOLOC_PREP is not 'v2': "
                     "they would be silently ignored")
if DEM_ON and os.environ.get("GEOLOC_AGL") == "1":
    raise ValueError("GEOLOC_PREP_DEM and GEOLOC_AGL (G2) both replace the height: use one")
if DEM_ON and not os.path.exists(DEM):
    raise FileNotFoundError(f"GEOLOC_PREP_DEM={DEM!r} does not exist")
if ON and (os.environ.get("GEOLOC_THERMAL_PREP") == "1" or os.environ.get("GEOLOC_THERMAL_CLAHE") == "1"):
    raise ValueError("GEOLOC_PREP=v2 replaces the TP1 hooks: unset GEOLOC_THERMAL_PREP / GEOLOC_THERMAL_CLAHE "
                     "(use GEOLOC_PREP_THERMAL=1 to test the denoiser)")

STATS = dict(frames=0, madcow_fallback=0, seconds=0.0, dem_frames=0, dem_active=0, dem_nodata=0)
_cache = {}


# ----------------------------------------------------------------------------------------------- lazy loads
def _nadir():
    """The vendored nadir.py (unmodified), loaded under its own module name: the old pipeline's M3 is also a
    file called nadir.py."""
    if "nadir" not in _cache:
        path = os.path.join(NEWPREP, "nadir.py")
        spec = importlib.util.spec_from_file_location("newprep_nadir", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["newprep_nadir"] = mod
        spec.loader.exec_module(mod)
        _cache["nadir"] = mod
    return _cache["nadir"]


def _tirpp():
    """tirpp.enhance always; tirpp.madcow (imports torch) only when MaDCoW is on."""
    if "tirpp" not in _cache:
        if NEWPREP not in sys.path:
            sys.path.append(NEWPREP)          # append: never shadow anything that is already importable
        from tirpp import enhance, geometry
        madcow = None
        if MADCOW:
            from tirpp import madcow
        _cache["tirpp"] = (enhance, geometry, madcow)
    return _cache["tirpp"]


def _thermal():
    if "thermal" not in _cache:
        d = os.environ.get("GEOLOC_PREP_THERMAL_DIR", os.path.join(NEWPREP, "thermal"))
        ck = os.environ.get("GEOLOC_PREP_THERMAL_CKPT", os.path.join(d, "restormer_thermal_merged.pth"))
        if not os.path.exists(ck):
            raise FileNotFoundError(f"GEOLOC_PREP_THERMAL=1 needs the Restormer weights, {ck} not found "
                                    "(set GEOLOC_PREP_THERMAL_CKPT; the checkpoint is not vendored)")
        if d not in sys.path:
            sys.path.append(d)
        from thermal_prep import ThermalPrep
        _cache["thermal"] = ThermalPrep(os.path.join(d, "camera_maps.npz"), ck)
    return _cache["thermal"]


def _demblock():
    """DEM 2's DemBlock with its own defaults (altitude ramp 400 -> 800 m, terrain override 2e -> 4e). The tile
    is read once into memory."""
    if "dem" not in _cache:
        d = os.path.join(NEWPREP, "dem")
        if d not in sys.path:
            sys.path.append(d)
        from dem_block import DemBlock
        _cache["dem"] = DemBlock(DEM, dem_type=DEM_TYPE)
    return _cache["dem"]


def dem_meta(meta, centre):
    """(meta with `alt` replaced by the gated height, info) for one frame; the frame's geometry then uses it.

    centre: (lat, lon) of the SEARCH CENTRE (common.priors()), the only position known before the match.
    Only the geometry changes: q01b writes the original `alt` to queries_direct.npz, which is what scoring uses.
    Falls back to alt itself (w = 0) when the take-off height is missing or the centre is outside the DEM
    (the block prints a one-time warning).
    """
    hd = _demblock().heights(dict(meta), anchor=(float(centre[0]), float(centre[1])))
    h = max(float(hd["h"]), H_FLOOR_M)
    nan = float("nan")
    dz = nan if hd["dz"] is None else float(hd["dz"])
    zg = nan if hd["z_ground"] is None else float(hd["z_ground"])
    STATS["dem_frames"] += 1
    STATS["dem_active"] += int(hd["w"] > 0)
    STATS["dem_nodata"] += int(dz != dz)
    return dict(meta, alt=h), dict(dem_w=float(hd["w"]), dem_dz=dz, dem_h=h, dem_z_ground=zg)


# ----------------------------------------------------------------------------------------------- geometry
def _window(res, R, h, size=CROP_PX):
    """The size x size window of the ortho that reproduces the old frame's geometry.

    nadir.py (old M3) centred its tile on the ground the frame's optical axis saw. Here that point is the
    ground hit of the principal ray: camera-frame (0, 0, 1) is the same ray after undistortion, so its NED
    direction is R[:, 2], and it reaches the ground at t = h / R[2, 2].

    The window origin is rounded to whole pixels (no resampling), and the offset reported is that of the
    window's ACTUAL centre, so the offset stays exact to the pixel instead of off by up to half a pixel.

    Ortho pixel (row, col) has its centre at N = n0 - row * gsd, E = e0 + col * gsd metres from the point
    straight below the drone (nadir.build_maps).  Returns (r0, c0, offset_n_m, offset_e_m).
    """
    d = R[:, 2]
    if d[2] <= 1e-6:
        raise RuntimeError("optical axis does not point at the ground")
    t = h / d[2]
    n_c, e_c = t * d[0], t * d[1]
    gsd, n0, e0 = res["gsd"], res["n0"], res["e0"]
    half = (size - 1) / 2.0
    r0 = int(round((n0 - n_c) / gsd - half))
    c0 = int(round((e_c - e0) / gsd - half))
    return r0, c0, n0 - (r0 + half) * gsd, e0 + (c0 + half) * gsd


def _cut(a, r0, c0, size, fill=0):
    """a[r0:r0+size, c0:c0+size], padded with `fill` where the window leaves the canvas."""
    out = np.full((size, size), fill, a.dtype)
    H, W = a.shape[:2]
    r1, c1 = max(r0, 0), max(c0, 0)
    r2, c2 = min(r0 + size, H), min(c0 + size, W)
    if r2 > r1 and c2 > c1:
        out[r1 - r0:r2 - r0, c1 - c0:c2 - c0] = a[r1:r2, c1:c2]
    return out


# ----------------------------------------------------------------------------------------------- main entry
def _compute(path, meta):
    """The preprocessing itself (see nadir_crop_v2, which adds the optional disk cache around it).

    tile_match is None unless GEOLOC_PREP_WALLIS=match; then it is the same ground, same grid, with the
    enhanced pixel values (for CFOG / X3 only).
    """
    import cv2
    t_start = time.perf_counter()
    nad = _nadir()
    enhance, tgeom, madcow = _tirpp()

    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    if raw.ndim == 3:
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    Hs, Ws = raw.shape[:2]
    cam = nad.Camera.from_row(meta, Ws, Hs)
    yaw, pitch, roll, alt = (float(meta[k]) for k in ("yaw", "pitch", "roll", "alt"))
    h = max(alt, 1.0)                                              # what nadir.to_nadir uses as height
    R = nad.cam_to_ned(yaw, pitch, roll)

    # 1. sensor cleanup on the raw sensor grid (before any resampling)
    x = raw.astype(np.float32)
    if THERMAL:
        x, _ = _thermal()(raw)

    # 2. intensity normalisation: only when a later step needs [0, 1] data
    if MADCOW or WALLIS != "off":
        x, _, _ = enhance.robust_normalize(x, None, 0.1, 99.9)

    # 3. geometry helpers: MaDCoW warp (kept in memory, no PNG round trip) or the raw sensor grid
    src_map, wmask, madcow_ok = None, None, False
    if MADCOW:
        try:
            tc = tgeom.Camera(fx=cam.fx, fy=cam.fy, cx=cam.cx, cy=cam.cy, k1=cam.dist[0], k2=cam.dist[1],
                              p1=cam.dist[2], p2=cam.dist[3], k3=cam.dist[4], width=Ws, height=Hs)
            warper = madcow.MaDCoWWarper(tc, mode="rect")
            warper.prepare(x)
            xw, wmask = warper.undistort(x), warper.mask.copy()
            ix, iy, iv = nad.invert_map(warper.map_x, warper.map_y, Ws, Hs, tol=INVERT_TOL_PX)
            # sensor pixels whose processed-frame sample falls on MaDCoW's own no-data are not valid ground
            iv &= nad._remap(wmask.astype(np.float32), ix, iy, 0) > 0.999
            src_map, madcow_ok = (ix, iy, iv), True
            x = xw
        except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as e:   # never ImportError
            STATS["madcow_fallback"] += 1
            print(f"WARNING prep_v2: MaDCoW failed on {os.path.basename(path)} ({type(e).__name__}: {e}); "
                  "falling back to the raw-geometry ortho for this frame", file=sys.stderr, flush=True)
            wmask = None
    t_warp = time.perf_counter()

    # 4. enhancement (pixel-local, so it can go before the ortho in either geometry)
    wal = None
    if WALLIS != "off":
        wal, _ = enhance.adaptive_wallis(x, wmask)
    track_ret = wal if WALLIS == "both" else x
    track_match = wal if WALLIS == "match" else None

    # 5. orthorectify every track on the same grid
    def ortho(img, gsd=None):
        r = nad.to_nadir(img, cam, yaw, pitch, roll, alt, gsd=gsd, src_map=src_map)
        if r is None:
            raise RuntimeError("nadir: the camera sees no ground within the off-nadir limit")
        return r

    res = ortho(track_ret)
    res_m = ortho(track_match, gsd=res["gsd"]) if track_match is not None else None
    if res_m is not None and (res_m["shape"] != res["shape"] or res_m["n0"] != res["n0"] or res_m["e0"] != res["e0"]):
        raise RuntimeError("prep_v2: the retrieval and match orthos are not on the same grid")

    # 6. the old frame's window
    r0, c0, off_n, off_e = _window(res, R, h)
    tile = _cut(res["ortho"].astype(np.float32), r0, c0, CROP_PX)
    valid = _cut(res["mask"], r0, c0, CROP_PX, False)
    if valid.mean() < MIN_VALID:
        raise RuntimeError(f"nadir tile is {valid.mean():.0%} valid")
    tile[~valid] = 0
    tile_m = None
    if res_m is not None:
        tile_m = _cut(res_m["ortho"].astype(np.float32), r0, c0, CROP_PX)
        tile_m[~valid] = 0

    now = time.perf_counter()
    STATS["frames"] += 1
    STATS["seconds"] += now - t_start
    geo = dict(offset_n_m=float(off_n), offset_e_m=float(off_e),
               bearing=0.0,                                   # the ortho is north-up already: no rotation
               tilt=float(res["tilt_deg"]), footprint_m=float(CROP_PX * res["gsd"]), crop_px=CROP_PX,
               prep_madcow_ok=int(madcow_ok), prep_warp_s=float(t_warp - t_start), prep_s=float(now - t_start))
    return tile, valid, geo, tile_m


def nadir_crop_v2(path, meta):
    """Drop-in for q01b.nadir_crop: (tile, valid, geo, tile_match).

    With GEOLOC_PREP_CACHE=<dir> the result is stored on disk and reused: q01b runs once per embedder (SAMF, then
    Config A) on the same frames, and MaDCoW costs ~2.5 s per frame, so the second run would repeat identical work.
    A cache entry is keyed by the frame, the switches and the height used, so a changed setting never hits a stale entry.
    """
    if not CACHE:
        return _compute(path, meta)
    import json
    stem = os.path.splitext(os.path.basename(path))[0]
    sig = f"t{int(THERMAL)}m{int(MADCOW)}w{WALLIS}d{int(DEM_ON)}_h{float(meta['alt']):.3f}"
    f = os.path.join(CACHE, f"{stem}_{sig}.npz")
    if os.path.exists(f):
        try:
            z = np.load(f, allow_pickle=False)
            return (z["tile"], z["valid"], json.loads(str(z["geo"])), z["tile_m"] if "tile_m" in z.files else None)
        except Exception:                                           # noqa: BLE001  (a half-written entry is just recomputed)
            pass
    tile, valid, geo, tile_m = _compute(path, meta)
    os.makedirs(CACHE, exist_ok=True)
    extra = {} if tile_m is None else {"tile_m": tile_m}
    tmp = f + ".tmp.npz"
    np.savez(tmp, tile=tile, valid=valid, geo=json.dumps(geo), **extra)
    os.replace(tmp, f)
    return tile, valid, geo, tile_m


def summary():
    """One line for the end of a run: how many frames, and how many MaDCoW fell back on."""
    n = max(STATS["frames"], 1)
    s = (f"prep_v2: {STATS['frames']} frames, {STATS['seconds'] / n:.2f} s/frame, "
         f"thermal={int(THERMAL)} madcow={int(MADCOW)} (fallbacks {STATS['madcow_fallback']}) wallis={WALLIS}")
    if DEM_ON:
        s += (f" dem={os.path.basename(DEM)} ({STATS['dem_active']}/{STATS['dem_frames']} frames with w>0, "
              f"{STATS['dem_nodata']} without a DEM height)")
    return s
