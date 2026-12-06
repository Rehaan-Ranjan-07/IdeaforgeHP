"""PREP v2: drop-in replacement for the UAV-frame step (`nadir_crop`) of q01b_queries_direct.py.

Off by default: with GEOLOC_PREP unset (or "v1") nothing here runs. It replaces q01b's M1 lens fit -> M2 tilt ->
M3 nadir.py -> M4 offset; every later step sees the same contract:

    tile    320 x 320 float, north-up ground at `footprint_m / 320` m/px, 0 where there is no ground
    valid   320 x 320 bool
    geo     offset_n_m / offset_e_m (tile centre minus drone, metres), bearing, tilt, footprint_m, crop_px

Independent switches (environment variables):

    GEOLOC_PREP=v2                 enable this module; alone it gives the geometry-only full-calibration ortho
                                   (K, k1 k2 k3 p1 p2, fx != fy)
    GEOLOC_PREP_THERMAL=1          ThermalPrep on the raw frame first (devignette + destripe + Restormer); an
                                   ablation, not a default
    GEOLOC_PREP_MADCOW=1           MaDCoW "rect" warp (in memory) before the ortho
    GEOLOC_PREP_MADCOW_IMPL=numpy|torch   MaDCoW implementation: numpy (default, low_alt/madcow_np.py, torch-free, same
                                   results on the Jetson) or torch (vendored tirpp/madcow.py)
    GEOLOC_PREP_FINAL=<folder>     the finalised preprocessing (third_party/final_prep, low_alt 2.0.0; order 3.0.0): sensor fix ->
                                   Restormer -> MaDCoW + Wallis -> CLAHE below 500 m, sensor fix -> MaDCoW + Wallis -> Restormer ->
                                   CLAHE from 500 m (its own branch switch, not the router's split), one DEM block. Needs
                                   GEOLOC_PREP_WALLIS=match and neither _THERMAL nor _MADCOW; its MaDCoW is low_alt/madcow_np.py
                                   (final_prep/tirpp/madcow.py is a shim); its DEM gate and anchor are its own (nadir_crop_final)
    GEOLOC_PREP_FINAL_FRAME=clahe|plain   which output of the finalised preprocessing is D's frame (low_alt 2.2.0). clahe
                                   (default): the final image after CLAHE (Restormer + MaDCoW + Wallis + CLAHE) is both the
                                   retrieval tile and the match tile (CFOG / X3 / B); plain: retrieval = `ortho`, match =
                                   `ortho_wallis` (the frame before CLAHE)
    GEOLOC_PREP_WALLIS=off|match|both
                                   adaptive Wallis contrast. "match": only the frame CFOG / X3 see (retrieval and
                                   vote keep the stretch look SAMF and Config A were trained on); "both": retrieval too
    GEOLOC_PREP_THERMAL_DIR / GEOLOC_PREP_THERMAL_CKPT
                                   ThermalPrep files (default: vendored thermal/; restormer_thermal_merged.pth
                                   is not vendored)
    GEOLOC_PREP_DEM=<tif or folder>
                                   DEM height gate (DemBlock.heights, single pass): geometry height becomes
                                   h = alt - w * dz, dz = DEM(search centre) - take-off height, w the fixed gate
                                   (0 below 400 m, ramp to 1 at 800 m, terrain override at |dz| >= 12 m).
                                   Scoring keeps the original alt. Needs `alt_takeoff_pt_dem` in the metadata.
    GEOLOC_PREP_DEM_TYPE=dsm|dtm   DEM error-budget class (default dsm = Copernicus GLO-30)

The DEM is read at the search centre (lat_sc / lon_sc, up to 5 km from the drone), never at the true position;
nothing here reads lat_gtruth / lon_gtruth. A per-cell DEM terrain ortho and a two-pass anchor are not implemented.

cv2, torch and rasterio are imported inside functions (see low_alt/__init__.py).
"""
import importlib.util
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NEWPREP = os.path.join(HERE, "third_party", "newprep")

CROP_PX = 320            # nadir.py's tile size (always 320 x 320).
MIN_VALID = 0.05         # As in uav_query.make_query: a mostly no-data tile is an error.
# nad.invert_map round-trip tolerance. Its default 0.01 px is below what cv2.remap's fixed-point interpolation
# reaches (OpenCV 4.10: median residual 0.015 px, p99 0.03 px), so only 25 % of the sensor passed and the ortho was
# 1 % valid. 0.05 px accepts 98 %, ~2.5 cm of ground at 100 m altitude, far below the scoring tolerance.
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
MADCOW_IMPL = _env("GEOLOC_PREP_MADCOW_IMPL", "numpy", ("numpy", "torch"))
WALLIS = _env("GEOLOC_PREP_WALLIS", "off", ("off", "match", "both"))
DEM = os.environ.get("GEOLOC_PREP_DEM", "")                    # GeoTIFF or folder of GeoTIFFs; "" = off.
DEM_TYPE = _env("GEOLOC_PREP_DEM_TYPE", "dsm", ("dsm", "dtm"))
DEM_ON = bool(DEM)
FINAL = os.environ.get("GEOLOC_PREP_FINAL", "")                # Folder of the finalised preprocessing (third_party/final_prep); "" = off.
FINAL_FRAME = _env("GEOLOC_PREP_FINAL_FRAME", "clahe", ("clahe", "plain"))   # Source: geoloc/prep_v2.py of the 6 Dec package.
CACHE = os.environ.get("GEOLOC_PREP_CACHE", "")                # Optional on-disk frame cache (see nadir_crop_v2).
H_FLOOR_M = 10.0         # Safety floor: the gated height is never below this.

# A misconfiguration fails loudly rather than silently running the v1 pipeline or applying a step twice.
if not ON and (THERMAL or MADCOW or WALLIS != "off" or DEM_ON or "GEOLOC_PREP_MADCOW_IMPL" in os.environ):
    raise ValueError("GEOLOC_PREP_THERMAL / _MADCOW / _MADCOW_IMPL / _WALLIS / _DEM are set but GEOLOC_PREP is not 'v2': "
                     "they would be silently ignored")
if ON and not MADCOW and "GEOLOC_PREP_MADCOW_IMPL" in os.environ:
    raise ValueError("GEOLOC_PREP_MADCOW_IMPL is set but GEOLOC_PREP_MADCOW is not 1: it would be silently ignored")
if FINAL and not ON:
    raise ValueError("GEOLOC_PREP_FINAL needs GEOLOC_PREP=v2")
if FINAL and (THERMAL or MADCOW or WALLIS != "match"):
    raise ValueError("GEOLOC_PREP_FINAL does the thermal / MaDCoW steps itself: unset GEOLOC_PREP_THERMAL / _MADCOW and set "
                     "GEOLOC_PREP_WALLIS=match")
if FINAL and not os.path.exists(os.path.join(FINAL, "main.py")):
    raise FileNotFoundError(f"GEOLOC_PREP_FINAL={FINAL!r}: no main.py there")
if DEM_ON and os.environ.get("GEOLOC_AGL") == "1":
    raise ValueError("GEOLOC_PREP_DEM and GEOLOC_AGL (G2) both replace the height: use one")
if DEM_ON and not os.path.exists(DEM):
    raise FileNotFoundError(f"GEOLOC_PREP_DEM={DEM!r} does not exist")
if ON and (os.environ.get("GEOLOC_THERMAL_PREP") == "1" or os.environ.get("GEOLOC_THERMAL_CLAHE") == "1"):
    raise ValueError("GEOLOC_PREP=v2 replaces the TP1 hooks: unset GEOLOC_THERMAL_PREP / GEOLOC_THERMAL_CLAHE "
                     "(use GEOLOC_PREP_THERMAL=1 to test the denoiser)")

STATS = dict(frames=0, madcow_fallback=0, seconds=0.0, dem_frames=0, dem_active=0, dem_nodata=0)
_cache = {}


def _nadir():
    """Load the vendored nadir.py under its own module name (the v1 pipeline's M3 is also called nadir.py)."""
    if "nadir" not in _cache:
        path = os.path.join(NEWPREP, "nadir.py")
        spec = importlib.util.spec_from_file_location("newprep_nadir", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["newprep_nadir"] = mod
        spec.loader.exec_module(mod)
        _cache["nadir"] = mod
    return _cache["nadir"]


def _tirpp():
    """Return (tirpp.enhance, tirpp.geometry, MaDCoW module or None), loaded once.

    The MaDCoW module is loaded only when MaDCoW is on: low_alt.madcow_np (GEOLOC_PREP_MADCOW_IMPL=numpy, the default;
    uses the vendored tirpp.geometry) or the vendored tirpp.madcow (torch; imports torch)."""
    if "tirpp" not in _cache:
        if NEWPREP not in sys.path:
            sys.path.append(NEWPREP)          # Appended so that it never shadows existing imports.
        from tirpp import enhance, geometry
        madcow = None
        if MADCOW and MADCOW_IMPL == "torch":
            from tirpp import madcow
        elif MADCOW:
            from . import madcow_np as madcow
        _cache["tirpp"] = (enhance, geometry, madcow)
    return _cache["tirpp"]


def _thermal():
    """Load ThermalPrep (devignette, destripe, Restormer) once."""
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
    """Load the DemBlock with its default gate (ramp 400 -> 800 m, terrain override 2e -> 4e) once; the tile is read
    into memory."""
    if "dem" not in _cache:
        d = os.path.join(NEWPREP, "dem")
        if d not in sys.path:
            sys.path.append(d)
        from dem_block import DemBlock
        _cache["dem"] = DemBlock(DEM, dem_type=DEM_TYPE)
    return _cache["dem"]


def dem_meta(meta, centre):
    """Return (meta with `alt` replaced by the gated height, info) for one frame.

    centre: (lat, lon) of the search centre (common.priors()), the only position known before matching.
    Only geometry uses the gated height; scoring keeps the original `alt`. Falls back to alt (w = 0)
    when the take-off height is missing or the centre is outside the DEM.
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


def _window(res, R, h, size=CROP_PX):
    """Return the size x size ortho window matching the geometry of the v1 frame (nadir.py).

    nadir.py centred its tile on the ground hit of the principal ray: camera (0, 0, 1) is the same ray after
    undistortion, NED direction R[:, 2], reaching the ground at t = h / R[2, 2].

    The origin is rounded to whole pixels (no resampling) and the reported offset is that of the window's
    actual centre, so it is exact rather than up to half a pixel off.

    Ortho pixel (row, col) is centred at N = n0 - row * gsd, E = e0 + col * gsd metres from the point below
    the drone (nadir.build_maps). Returns (r0, c0, offset_n_m, offset_e_m).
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
    """Return a[r0:r0+size, c0:c0+size], padded with `fill` outside the canvas."""
    out = np.full((size, size), fill, a.dtype)
    H, W = a.shape[:2]
    r1, c1 = max(r0, 0), max(c0, 0)
    r2, c2 = min(r0 + size, H), min(c0 + size, W)
    if r2 > r1 and c2 > c1:
        out[r1 - r0:r2 - r0, c1 - c0:c2 - c0] = a[r1:r2, c1:c2]
    return out


def _compute(path, meta):
    """Preprocess one frame and return (tile, valid, geo, tile_match); nadir_crop_v2 adds the cache.

    tile_match is None unless GEOLOC_PREP_WALLIS=match; it is then the same grid with enhanced pixel values (CFOG / X3 only).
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
    h = max(alt, 1.0)                                              # Height as nadir.to_nadir uses it.
    R = nad.cam_to_ned(yaw, pitch, roll)

    # Sensor cleanup on the raw grid, before any resampling.
    x = raw.astype(np.float32)
    if THERMAL:
        x, _ = _thermal()(raw)

    # Normalise only when a later step needs [0, 1] data.
    if MADCOW or WALLIS != "off":
        x, _, _ = enhance.robust_normalize(x, None, 0.1, 99.9)

    # MaDCoW warp (in memory) or the raw sensor grid.
    src_map, wmask, madcow_ok = None, None, False
    if MADCOW:
        try:
            tc = tgeom.Camera(fx=cam.fx, fy=cam.fy, cx=cam.cx, cy=cam.cy, k1=cam.dist[0], k2=cam.dist[1],
                              p1=cam.dist[2], p2=cam.dist[3], k3=cam.dist[4], width=Ws, height=Hs)
            warper = madcow.MaDCoWWarper(tc, mode="rect")
            warper.prepare(x)
            xw, wmask = warper.undistort(x), warper.mask.copy()
            ix, iy, iv = nad.invert_map(warper.map_x, warper.map_y, Ws, Hs, tol=INVERT_TOL_PX)
            # Sensor pixels whose processed-frame sample falls on MaDCoW's own no-data are not valid ground.
            iv &= nad._remap(wmask.astype(np.float32), ix, iy, 0) > 0.999
            src_map, madcow_ok = (ix, iy, iv), True
            x = xw
        except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as e:   # ImportError is not caught.
            STATS["madcow_fallback"] += 1
            print(f"WARNING prep_v2: MaDCoW failed on {os.path.basename(path)} ({type(e).__name__}: {e}); "
                  "falling back to the raw-geometry ortho for this frame", file=sys.stderr, flush=True)
            wmask = None
    t_warp = time.perf_counter()

    # Wallis is pixel-local, so it can precede the ortho in either geometry.
    wal = None
    if WALLIS != "off":
        wal, _ = enhance.adaptive_wallis(x, wmask)
    track_ret = wal if WALLIS == "both" else x
    track_match = wal if WALLIS == "match" else None

    # Orthorectify every track on the same grid.
    def ortho(img, gsd=None):
        r = nad.to_nadir(img, cam, yaw, pitch, roll, alt, gsd=gsd, src_map=src_map)
        if r is None:
            raise RuntimeError("nadir: the camera sees no ground within the off-nadir limit")
        return r

    res = ortho(track_ret)
    res_m = ortho(track_match, gsd=res["gsd"]) if track_match is not None else None
    if res_m is not None and (res_m["shape"] != res["shape"] or res_m["n0"] != res["n0"] or res_m["e0"] != res["e0"]):
        raise RuntimeError("prep_v2: the retrieval and match orthos are not on the same grid")

    # Cut the v1 frame's window.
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
               bearing=0.0,                                   # The ortho is already north-up.
               tilt=float(res["tilt_deg"]), footprint_m=float(CROP_PX * res["gsd"]), crop_px=CROP_PX,
               prep_madcow_ok=int(madcow_ok), prep_warp_s=float(t_warp - t_start), prep_s=float(now - t_start))
    return tile, valid, geo, tile_m


def _final():
    """Load the finalised Preprocessor once (Restormer, camera maps, DEM block) and return it."""
    if "final" not in _cache:
        sys.path.insert(0, FINAL)
        try:
            from bridge import load                            # The final folder's modules, isolated from D's own ppt / tirpp.
        finally:
            sys.path.remove(FINAL)
        ck = os.environ.get("GEOLOC_PREP_THERMAL_CKPT", "")
        wdir = os.path.dirname(ck) if ck and os.path.exists(os.path.join(os.path.dirname(ck), "camera_maps.npz")) else \
            os.path.join(FINAL, "weights")
        if not os.path.exists(os.path.join(wdir, "restormer_thermal_merged.pth")) and os.path.exists(ck):
            # The Preprocessor wants the checkpoint and camera_maps.npz in one folder; the models folder is read-only and may hold
            # only the checkpoint. camera_maps.npz is vendored (newprep/thermal, sha256 ebedd7fc..., = the final chain's).
            import tempfile
            wdir = tempfile.mkdtemp(prefix="final_prep_weights_")
            os.symlink(os.path.abspath(ck), os.path.join(wdir, "restormer_thermal_merged.pth"))
            cj = os.path.splitext(os.path.abspath(ck))[0] + ".json"
            if os.path.exists(cj):                                  # Pruned checkpoint with its widths in a side file.
                os.symlink(cj, os.path.join(wdir, "restormer_thermal_merged.json"))
            os.symlink(os.path.join(NEWPREP, "thermal", "camera_maps.npz"), os.path.join(wdir, "camera_maps.npz"))
        _cache["F"] = F = load(weights_dir=wdir, dem=DEM or None, dem_type=DEM_TYPE)
        _cache["final"] = F.pp
    return _cache["final"]


def _compute_final(path, meta, centre):
    """Return (tile, valid, geo, tile_match) from the finalised preprocessing. meta keeps the original alt (the branch
    and the DEM gate are the final chain's); centre = search centre (lat, lon), the DEM anchor."""
    import cv2
    t_start = time.perf_counter()
    pp = _final()
    R_nc_from_ps, Window = _cache["F"].R_nc_from_ps, _cache["F"].Window
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    if raw.ndim == 3:
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    anchor = (float(centre[0]), float(centre[1])) if centre is not None else None
    hd = pp.dem.heights(dict(meta), anchor)                    # The same call DemBlock.process makes (deterministic).
    h = max(float(hd["h"]), 1.0)
    R = R_nc_from_ps(float(meta["yaw"]), float(meta["pitch"]), float(meta["roll"]))
    d = R[:, 2]
    if d[2] <= 1e-6:
        raise RuntimeError("optical axis does not point at the ground")
    fx, fy = float(meta["cam_fx"]), float(meta["cam_fy"])
    gsd = h / (0.5 * (fx + fy))                                # nadir.py's native GSD (h / f): D's tile scale is unchanged.
    t = h / d[2]
    n_c, e_c = t * d[0], t * d[1]                              # Principal ray's ground hit (flat, gated height).
    half = (CROP_PX - 1) / 2.0
    win = Window(gsd, CROP_PX, CROP_PX, half - e_c / gsd, half + n_c / gsd)
    o = pp.process(raw, dict(meta), window=win, gsd=gsd, anchor=anchor)
    valid = np.asarray(o["mask"], bool)
    if valid.mean() < MIN_VALID:
        raise RuntimeError(f"nadir tile is {valid.mean():.0%} valid")
    if FINAL_FRAME == "clahe":                                 # The final image after CLAHE is the frame everywhere.
        if o.get("ortho_clahe") is None:
            raise RuntimeError("GEOLOC_PREP_FINAL_FRAME=clahe but the preprocessing produced no ortho_clahe (clahe_after off?)")
        tile = np.where(valid, o["ortho_clahe"], 0).astype(np.float32)
        tile_m = tile.copy()
    else:
        tile = np.where(valid, o["ortho"], 0).astype(np.float32)
        tile_m = np.where(valid, o["ortho_wallis"], 0).astype(np.float32) if o["ortho_wallis"] is not None else None
    now = time.perf_counter()
    STATS["frames"] += 1
    STATS["seconds"] += now - t_start
    if DEM_ON:
        STATS["dem_frames"] += 1
        STATS["dem_active"] += int(o["dem_weight"] > 0)
        STATS["dem_nodata"] += int(hd["dz"] != hd["dz"])
    geo = dict(offset_n_m=float(n_c), offset_e_m=float(e_c), bearing=0.0,
               tilt=float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))), footprint_m=float(CROP_PX * gsd), crop_px=CROP_PX,
               prep_madcow_ok=1, prep_warp_s=float(o["times_ms"].get("madcow", 0)) / 1e3, prep_s=float(now - t_start),
               prep_branch=o["branch"], prep_frame=FINAL_FRAME, dem_w=float(o["dem_weight"]), dem_mode=o["dem_mode"], dem_h=float(o["h"]),
               dem_dz=float(hd["dz"]) if hd["dz"] == hd["dz"] else float("nan"))
    return tile, valid, geo, tile_m


def nadir_crop_final(path, meta, centre):
    """Drop-in for q01b.nadir_crop with the finalised preprocessing (GEOLOC_PREP_FINAL); optional disk cache as in v2."""
    if not CACHE:
        return _compute_final(path, meta, centre)
    import json
    stem = os.path.splitext(os.path.basename(path))[0]
    c = "none" if centre is None else f"{float(centre[0]):.6f}_{float(centre[1]):.6f}"
    f = os.path.join(CACHE, f"{stem}_final_{FINAL_FRAME}_d{int(DEM_ON)}_a{float(meta['alt']):.3f}_c{c}.npz")
    if os.path.exists(f):
        try:
            z = np.load(f, allow_pickle=False)
            return (z["tile"], z["valid"], json.loads(str(z["geo"])), z["tile_m"] if "tile_m" in z.files else None)
        except Exception:                                           # noqa: BLE001  (a half-written entry is recomputed)
            pass
    tile, valid, geo, tile_m = _compute_final(path, meta, centre)
    os.makedirs(CACHE, exist_ok=True)
    extra = {} if tile_m is None else {"tile_m": tile_m}
    tmp = f + ".tmp.npz"
    np.savez(tmp, tile=tile, valid=valid, geo=json.dumps(geo), **extra)
    os.replace(tmp, f)
    return tile, valid, geo, tile_m


def nadir_crop_v2(path, meta):
    """Drop-in for q01b.nadir_crop: (tile, valid, geo, tile_match).

    GEOLOC_PREP_CACHE=<dir> caches results (q01b runs once per embedder on the same frames and MaDCoW costs ~2.5 s/frame).
    Entries are keyed by frame, switches and height, so a changed setting never hits a stale entry.
    """
    if not CACHE:
        return _compute(path, meta)
    import json
    stem = os.path.splitext(os.path.basename(path))[0]
    sig = f"t{int(THERMAL)}m{int(MADCOW)}{MADCOW_IMPL[0] if MADCOW else ''}w{WALLIS}d{int(DEM_ON)}_h{float(meta['alt']):.3f}"
    f = os.path.join(CACHE, f"{stem}_{sig}.npz")
    if os.path.exists(f):
        try:
            z = np.load(f, allow_pickle=False)
            return (z["tile"], z["valid"], json.loads(str(z["geo"])), z["tile_m"] if "tile_m" in z.files else None)
        except Exception:                                           # noqa: BLE001  (a half-written entry is recomputed)
            pass
    tile, valid, geo, tile_m = _compute(path, meta)
    os.makedirs(CACHE, exist_ok=True)
    extra = {} if tile_m is None else {"tile_m": tile_m}
    tmp = f + ".tmp.npz"
    np.savez(tmp, tile=tile, valid=valid, geo=json.dumps(geo), **extra)
    os.replace(tmp, f)
    return tile, valid, geo, tile_m


def summary():
    """Return the end-of-run summary line: frames processed, MaDCoW fallbacks and DEM use."""
    n = max(STATS["frames"], 1)
    if FINAL:
        s = f"prep_v2 FINAL ({FINAL}, frame={FINAL_FRAME}): {STATS['frames']} frames, {STATS['seconds'] / n:.2f} s/frame"
        if DEM_ON:
            s += f" dem={os.path.basename(DEM)} ({STATS['dem_active']}/{STATS['dem_frames']} frames with w>0)"
        return s
    s = (f"prep_v2: {STATS['frames']} frames, {STATS['seconds'] / n:.2f} s/frame, "
         f"thermal={int(THERMAL)} madcow={int(MADCOW)}{f' ({MADCOW_IMPL})' if MADCOW else ''} "
         f"(fallbacks {STATS['madcow_fallback']}) wallis={WALLIS}")
    if DEM_ON:
        s += (f" dem={os.path.basename(DEM)} ({STATS['dem_active']}/{STATS['dem_frames']} frames with w>0, "
              f"{STATS['dem_nodata']} without a DEM height)")
    return s
