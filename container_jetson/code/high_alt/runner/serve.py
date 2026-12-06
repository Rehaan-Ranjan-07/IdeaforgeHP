"""Serve the high-altitude pipeline: load() once before READY, then localize_one() once per metadata row.

Target: Jetson Orin NX 16 GB (15 W), JetPack 6.x / L4T R36.4, Python 3.10.12, torch 2.8.0 (Jetson build, CUDA 12.6),
numpy 1.26.4, OpenCV 4.10.0.84, scipy 1.15.3, rasterio 1.4.4, pyproj 3.7.1; the x86 GPU server runs the same code.
No pandas.

Replaces the batch loop of code_v7_fast's scripts/run_frame.py for the competition's `run serve` protocol
(interface/SPEC.md sections 2-3): one image at a time, with one metadata row of strings per image.

    state = load()                                     # before READY (untimed, <= 10 min)
    fix = localize_one(image_path, meta, state)        # per row: (lat, lon, confidence) or None (= no_match)

load(map_dir, preprocess_dir, models_dir, log)
    1. Logs high_alt.versions() and SETTINGS.
    2. high_alt.map_prep.prepare.ensure_prepared(map_dir, preprocess_dir, scratch_dir, verify=True, check_hashes=True)
       returns the map paths to open and the folder of the hashed map cache, from a valid /data/preprocess made from maps
       with the same SHA-256. A missing or mismatching output raises (serve never builds map artefacts; only
       GEOLOC_PREP_AT_SERVE=1, for tests, builds them into scratch_dir under /tmp), and pipeline_high then answers
       no_match for every high-altitude frame.
    3. high_alt.map_prep.cache.set_cache_root(cache_root, cache_names) (the preprocessing's cache names, from the
       manifest), then Locator(maps, map_cache=True, ...), which is run_frame.py's Locator call with run_tile.sh's flags
       (SETTINGS below); the map cache is verified by SHA-256 there.
    4. DEM: <models_dir>/dem when it holds .tif/.tiff tiles (the same test as code_v7_fast/run.py find_dem). Without a
       DEM a warning is logged and the `demgate` step is dropped (v7's run.py behaviour): the metadata altitude is the
       height, there are no terrain-following coarse bands and the tilt refinement assumes flat ground.
    5. Preprocessor(steps, weights_dir=<models_dir>/high_alt/weights if that folder exists, else image_proc's own
       resolution: $HIGH_ALT_WEIGHTS, /data/models/high_alt/weights, the repo copy).
    6. Warm-up (on by default when CUDA is visible; HIGH_ALT_WARMUP=1 forces it, 0 switches it off): one synthetic
       frame (seeded smooth noise, kit-like camera, map centre, alt 1000 m) runs through the Preprocessor and the
       Locator, so that the first real frame does not spend part of its 30 s on the CUDA context and lazy kernel
       loading, cuFFT, cuDNN and Restormer initialisation. It cannot change later answers: every per-frame cache is
       reset afterwards (FLAT_CACHE, the Locator's deadline and warning set, the map's level-usage counters; the CUDA
       caching allocator is emptied), and the Locator, Preprocessor, map and DEM keep no other state between frames
       (FLAT_CACHE is also reset at the start of every locate). Checked: identical RESULT lines with and without the
       warm-up.
    Also on CUDA: torch.backends.cuda.cufft_plan_cache.max_size = CUFFT_PLAN_CACHE (64). The map windows change size
    from frame to frame, so the default cache (4096 plans) would keep growing over a long run on the 16 GB shared-memory
    Orin; a re-created plan computes the same numbers.

localize_one(image_path, meta, state)
    meta is the row as a dict of strings. meta_from_strings() converts exactly the numeric columns the pipeline reads
    (NUMERIC_COLUMNS) the way pandas.read_csv did in v7: the float of the text, pandas' NA tokens ('' 'nan' 'NA' 'NULL'
    ...) -> NaN, and any other unparseable text kept as the string (as a one-row pandas column of that text would be).
    Checked bit for bit against v7's pandas 3.1.1 (correctly rounded, = Python float()); the default C parser of
    pandas 2.x differs by 1 ULP on some inputs with >= 15 significant digits. v7 got an int for "200"; every reader
    converts it with float(). filename and every other column stay strings. Angles reach the code exactly as written:
    pitch / roll in [0, 360) are not wrapped (v7 also got 352.0 for "352"; the attitude code handles it). Then the
    per-frame body of run_frame.py runs: cv2.imread(IMREAD_UNCHANGED) -> Preprocessor(img, meta) ->
    Locator.locate(img, meta). An exception affects this frame only (torch.cuda.empty_cache() on CUDA, status
    "error"); the 30 s frame_time_limit is enforced inside the Locator (checked between stages; a frame past it is
    no_match or refused, never an unverified answer).
    Status ok -> (lat, lon, confidence); refused / no_match / error (including a time-limit stop, column `timeout`) ->
    None, with the reason and the would-be answer (lat_answer / lon_answer) logged to stderr.
    Everything the pipeline prints goes to stderr (stdout is redirected while load / localize_one run), so stdout
    carries only the READY / RESULT lines of code/run.

Confidence (setting `confidence` off, the default) = tile consensus (`tile_cons`, clipped to [0, 1]): the share of the
3 x 3 tiles of the flattened photo that, each searched +-250 m on its own, land within 2 PS sigma of the answer. v7
computes it for every answered frame (it is the refusal statistic of the tile rule, so an answered frame has >= 5/9).
It is a calibrated agreement fraction rather than a raw correlation (the fine CFOG score is in [-1, 1] and not
comparable across terrain), and on code_v7_fast's development sets correct answers had a median of ~0.89 and wrong ones
~0.1-0.2. The scoring does not use it.
With `confidence` on (7.3.0, HIGH_ALT_CONF=1): runner.confidence.of_values(tile_cons, answer_rank) = clip(tile_cons, 0.02,
0.99), at most 0.5 when the answer came from coarse rank 2..topk (cand_fallback, on in SETTINGS); calibration audit in
high_alt/CONFIDENCE.md.

SETTINGS (the one place; = code_v7_fast/run_tile.sh with FAST=all and every other scripts/run_frame.py default):
    fast                 "all,-prefetch,cand_fallback"
                                          run_tile.sh FAST=all; `prefetch` is the only flag that acts outside the package
                                          (run_frame.py reads frame k+1 in a thread while frame k is matched; answers
                                          unchanged). Serve gets one image at a time, so it is switched off explicitly.
                                          cand_fallback / fallback_quick_vote are opt-in and not part of "all";
                                          cand_fallback is switched on by name (rank 1 refused by the tile vote -> coarse
                                          ranks 2..topk get the same chain, first pass answered; frames rank 1 answers are
                                          untouched). fallback_quick_vote stays off.
    area_radius_m        5000.0           --area-radius 5000 (whole-area mode, start point up to 5 km off)
    topk                 4                --topk 4
    area_pool            2                run_frame default (pooled coarse fingerprint, low frames only)
    edge_ksize           3                --edge-ksize 3 (Sobel 3x3 CFOG)
    reject_rule          "tile"           --reject tile (answer iff tile consensus >= 5/9 with >= 5 valid tiles)
    reject_thr           None             default bar of the rule (5/9)
    skip_fine_if_refused False            run_frame default (gap rules only)
    search_m             70.0             run_frame default (near mode only, unused at radius 5000)
    map_offset_ne        None             run_frame default (no known map shift)
    height_temps_c       (10, 20, 30, 40, 50)   --height-temps 10,20,30,40,50 (height sweep, tile rule)
    coarse_only, no_fine False, False     run_frame defaults
    fine_stage           "rank1"          --fine-stage rank1
    map_cache            True             --map-cache (hashed pre-shrunk copies, SHA-256 verified at load)
    preprocess           "restormer,madcow,demgate"   --preprocess (demgate dropped when there is no DEM)
    fallback_thr / fallback_min_score / fallback_gate   None / 0.10 / 5/9   run_frame defaults (bars used by cand_fallback)
    coarse_temp_max      25.0             run_frame default (code_v7_fast: coarse bands allow +3.9 % barometric error)
    coarse_centre_temp   None             run_frame default (off)
    frame_time_limit_s   30.0             the protocol's limit per row (run_frame's default was 25.0); checked between stages
    trace                False            run_tile.sh writes --trace; it only adds a JSON log column (never an answer),
                                          so serve leaves it off
    coarse_precomputed   False            the coarse search reads the +-5 km map window and computes its features every
                                          frame. True (dev runs only: HIGH_ALT_SETTINGS_JSON='{"coarse_precomputed": true}')
                                          crops precomputed map features instead (<preprocess>/high_alt/coarse_feat/,
                                          map_prep/coarse_feat.py), which only prepare.run(build_coarse=True) builds;
                                          code/preprocess does not.
    confidence           False            7.3.0: the final_highalt v2 confidence (runner/confidence.py) instead of the
                                          plain tile consensus as the RESULT confidence. Off by default;
                                          HIGH_ALT_CONF=1 turns it on (0 forces it off). Never changes an answer.
    The Locator's own defaults (max_off_nadir_deg 60, refine True) are not passed, as in run_frame.py.

Environment (local testing; the defaults are the container paths):
    GEOLOC_MAP_DIR (/data/map), GEOLOC_PREPROCESS_DIR (/data/preprocess), GEOLOC_MODELS_DIR (/data/models),
    GEOLOC_SCRATCH_DIR (/tmp/high_alt_prep), HIGH_ALT_WARMUP (auto|0|1), PPT_DEVICE=cpu (force CPU, v7's switch).
    HIGH_ALT_CONF=1|0: setting `confidence` on / off (default off).
    HIGH_ALT_SETTINGS_JSON: a JSON object merged over SETTINGS, for CPU equivalence tests only (logged as a warning;
    never set it in the container).
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time
import traceback

__version__ = "7.3.1"

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")        # As in run_tile.sh; only matters where two OpenMP runtimes load

MAP_DIR = os.environ.get("GEOLOC_MAP_DIR", "/data/map")
PREPROCESS_DIR = os.environ.get("GEOLOC_PREPROCESS_DIR", "/data/preprocess")
MODELS_DIR = os.environ.get("GEOLOC_MODELS_DIR", "/data/models")
SCRATCH_DIR = os.environ.get("GEOLOC_SCRATCH_DIR", "/tmp/high_alt_prep")

SETTINGS = dict(
    fast="all,-prefetch,cand_fallback",
    area_radius_m=5000.0,
    topk=4,
    area_pool=2,
    edge_ksize=3,
    reject_rule="tile",
    reject_thr=None,
    skip_fine_if_refused=False,
    search_m=70.0,
    map_offset_ne=None,
    height_temps_c=(10.0, 20.0, 30.0, 40.0, 50.0),
    coarse_only=False,
    no_fine=False,
    fine_stage="rank1",
    map_cache=True,
    preprocess="restormer,madcow,demgate",
    fallback_thr=None,
    fallback_min_score=0.10,
    fallback_gate=5 / 9,
    coarse_temp_max=25.0,
    coarse_centre_temp=None,
    frame_time_limit_s=30.0,
    trace=False,
    coarse_precomputed=False,
    confidence=False,
)

# Metadata columns the pipeline reads as numbers (runner/locate.py, image_proc/photo/camera.py camera_from_meta,
# image_proc/tirpp/geometry.py Camera.from_metadata_row); every other column stays a string.
NUMERIC_COLUMNS = ("lat_sc", "lon_sc", "alt", "alt_takeoff_pt_dem", "yaw", "pitch", "roll", "cam_fx", "cam_fy", "cam_cx",
                   "cam_cy", "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2")
# Default na_values of pandas.read_csv (pandas 2.x/3.x): these texts become NaN.
PANDAS_NA = frozenset(("", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>",
                       "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null"))
CUFFT_PLAN_CACHE = 64
_DEM_EXT = (".tif", ".tiff")


def _log_stderr(msg):
    print(f"[high_alt] {msg}", file=sys.stderr, flush=True)


@contextlib.contextmanager
def _quiet_stdout():
    """Redirect stdout to stderr: the pipeline prints its notes with print(), and stdout belongs to the protocol."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


def settings():
    """Return SETTINGS with HIGH_ALT_SETTINGS_JSON merged over it (tests only) and the HIGH_ALT_CONF switch applied."""
    s = dict(SETTINGS)
    extra = os.environ.get("HIGH_ALT_SETTINGS_JSON", "").strip()
    if extra:
        over = json.loads(extra)
        bad = sorted(set(over) - set(SETTINGS))
        if bad:
            raise ValueError(f"HIGH_ALT_SETTINGS_JSON: unknown settings {bad}")
        if "height_temps_c" in over and over["height_temps_c"] is not None:
            over["height_temps_c"] = tuple(float(t) for t in over["height_temps_c"])
        s.update(over)
    conf = os.environ.get("HIGH_ALT_CONF", "").strip()
    if conf:                                                     # 7.3.0: confidence switch (no answer depends on it)
        if conf not in ("0", "1"):
            raise ValueError(f"HIGH_ALT_CONF={conf!r}: expected 0 or 1")
        s["confidence"] = conf == "1"
    return s


def answer_confidence(o, on):
    """Return the confidence printed after `match` for an answered row o of Locator.locate().

    on (setting `confidence`, off by default): runner.confidence.of_values (final_highalt v2); off: the tile
    consensus clipped to [0, 1] (7.2.0)."""
    stat = o.get("tile_cons", float("nan"))
    if on:
        from high_alt.runner import confidence
        rank = o.get("answer_rank", 1)
        return confidence.of_values(stat, rank if _finite(rank) else 1)
    return min(1.0, max(0.0, float(stat) if _finite(stat) else 0.0))


def _to_number(v):
    """Convert one metadata value to float as pandas.read_csv does for a one-row CSV (NaN for pandas' NA tokens).

    Text that is not a number is returned unchanged (pandas would also keep it as a string)."""
    if not isinstance(v, str):
        return float(v) if isinstance(v, (int, float)) else v
    if v in PANDAS_NA:                 # Exact tokens only: pandas keeps "  " as text
        return float("nan")
    s = v.strip()
    if "_" in s:                       # Python's float() accepts "1_000", pandas does not
        return v
    try:
        return float(s)
    except ValueError:
        return v


def meta_from_strings(meta):
    """Convert the metadata row (dict of strings from code/run) into the dict the pipeline receives.

    NUMERIC_COLUMNS become floats (see _to_number); every other column (filename, ...) is unchanged. Missing columns
    stay missing (as in v7)."""
    return {k: (_to_number(v) if k in NUMERIC_COLUMNS else v) for k, v in meta.items()}


def find_dem(models_dir):
    """Return <models_dir>/dem if it holds elevation tiles (.tif/.tiff anywhere below it), else None (code_v7_fast/run.py)."""
    d = os.path.join(models_dir, "dem")
    if not os.path.isdir(d):
        return None
    for _root, _dirs, files in os.walk(d, followlinks=True):
        if any(os.path.splitext(f)[1].lower() in _DEM_EXT for f in files):
            return d
    return None


def _map_centre_latlon(raster):
    """Return (lat, lon) of the centre of the first map file (the warm-up position)."""
    from pyproj import Transformer
    ds = raster.parts[0].ds if hasattr(raster, "parts") else raster.ds
    b = ds.bounds
    x, y = (b.left + b.right) / 2.0, (b.bottom + b.top) / 2.0
    lon, lat = Transformer.from_crs(ds.crs, "EPSG:4326", always_xy=True).transform(x, y)
    return float(lat), float(lon)


def _reset_frame_state(state):
    """Reset the per-frame caches to their state after load (between frames and after the warm-up)."""
    from high_alt.runner.pipeline import FLAT_CACHE
    FLAT_CACHE.reset()
    loc = state["loc"]
    loc._deadline = None
    loc.map.level_usage(reset=True)
    if state["cuda"]:
        import torch
        torch.cuda.empty_cache()


def _warmup(state, log):
    """Run one synthetic frame through the whole per-frame path (GPU initialisation before READY); see the module docstring."""
    import cv2
    import numpy as np
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    noise = cv2.GaussianBlur(rng.standard_normal((256, 320)).astype(np.float32), (0, 0), 2.0)
    img = np.clip(22000 + 3000 * noise / max(float(noise.std()), 1e-6), 1, 65535).astype(np.uint16)
    lat, lon = _map_centre_latlon(state["loc"].map)
    meta = dict(filename="warmup.png", lat_sc=lat, lon_sc=lon, alt=1000.0, alt_takeoff_pt_dem=float("nan"), yaw=0.0,
                pitch=0.0, roll=0.0, cam_fx=200.27, cam_fy=200.2, cam_cx=158.88, cam_cy=131.69, cam_k1=-0.257,
                cam_k2=0.0483, cam_k3=0.0, cam_p1=0.000122, cam_p2=0.00147)
    if state["loc"].dem is not None:
        z = state["loc"]._ground(lat, lon)
        if z is not None:
            meta["alt_takeoff_pt_dem"] = z
    try:
        with _quiet_stdout():
            o, _ = _run_frame(state, img, meta)
        log(f"warm-up: {time.perf_counter() - t0:.1f} s (status {o.get('status')}, {o.get('error', '')})")
    except Exception as e:  # noqa: BLE001  (the warm-up must never stop the start-up)
        log(f"warm-up failed (ignored): {type(e).__name__}: {e}")
    finally:
        state["loc"]._warned.clear()            # Real frames log their own warnings
        _reset_frame_state(state)
        if state["cuda"]:
            import torch
            torch.cuda.reset_peak_memory_stats()


def load(map_dir=MAP_DIR, preprocess_dir=PREPROCESS_DIR, models_dir=MODELS_DIR, log=_log_stderr):
    """Do everything that runs once before READY and return the state for localize_one()."""
    t0 = time.perf_counter()
    import high_alt
    from high_alt.common import fast
    from high_alt.image_proc import Preprocessor, parse_steps
    from high_alt.map_prep import cache as map_cache
    from high_alt.map_prep.prepare import ensure_prepared
    from high_alt.runner import reject
    from high_alt.runner.locate import Locator

    s = settings()
    log(f"versions: {json.dumps(high_alt.versions(), sort_keys=True)} | serve {__version__}")
    over = {k: v for k, v in s.items() if SETTINGS.get(k) != v and k != "confidence"}
    if over:
        log(f"WARNING: HIGH_ALT_SETTINGS_JSON overrides the competition settings: {over} (tests only)")
    log(f"confidence: {'final_highalt v2 (clip(tile_cons, 0.02, 0.99), fallback <= 0.5)' if s['confidence'] else 'tile consensus (7.2.0)'}"
        f"{' [HIGH_ALT_CONF=' + os.environ['HIGH_ALT_CONF'].strip() + ']' if os.environ.get('HIGH_ALT_CONF', '').strip() else ''}")
    log(f"settings: {json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in s.items()})}")
    log(f"folders: map {map_dir} | preprocess {preprocess_dir} | models {models_dir} | scratch {SCRATCH_DIR}")
    fast.set_flags(s["fast"])
    with _quiet_stdout():
        import torch
        cuda = torch.cuda.is_available()
        if cuda:
            torch.backends.cuda.cufft_plan_cache.max_size = CUFFT_PLAN_CACHE
        # verify=True: SHA-256 of the maps and their copies (a mismatch raises; nothing is built at serve).
        # check_hashes=True: the source maps must also match the manifest's SHA-256, not only path and size.
        prep = ensure_prepared(map_dir=map_dir, preprocess_dir=preprocess_dir, scratch_dir=SCRATCH_DIR, log=log,
                               verify=True, check_hashes=True)
        maps, cache_root = list(prep["maps"]), prep["cache_root"]
        log(f"maps: {maps} | map cache: {cache_root}")
        map_cache.set_cache_root(cache_root, prep["cache_names"])    # the names the preprocessing gave each map's cache
        dem = find_dem(models_dir)
        steps = parse_steps(s["preprocess"])
        if dem is None:
            log(f"WARNING: no DEM in {os.path.join(models_dir, 'dem')}: running without the DEM (terrain-following "
                "height bands and the DEM gate are off).")
            steps = tuple(x for x in steps if x != "demgate")
        cfeat = None
        if s["coarse_precomputed"]:
            from high_alt.map_prep.coarse_feat import CoarseFeatures
            if prep.get("coarse_feat"):
                try:
                    cfeat = CoarseFeatures.load(prep["coarse_feat"], verify=True, log=log)
                    if cfeat.edge_ksize != int(s["edge_ksize"]):
                        log(f"WARNING: precomputed coarse features use sobel{cfeat.edge_ksize}, the run sobel"
                            f"{s['edge_ksize']}: not used")
                        cfeat = None
                except Exception as e:  # noqa: BLE001  (optional speed-up: fall back to on-the-fly features)
                    log(f"WARNING: precomputed coarse features not usable ({type(e).__name__}: {e}); on the fly")
                    cfeat = None
            else:
                log("WARNING: coarse_precomputed is on but the preprocess output has no coarse features; on the fly")
        loc = Locator(maps, dem_dir=dem, area_radius_m=s["area_radius_m"], topk=s["topk"], area_pool=s["area_pool"],
                      edge_ksize=s["edge_ksize"], reject_rule=s["reject_rule"], reject_thr=s["reject_thr"],
                      skip_fine_if_refused=s["skip_fine_if_refused"], search_m=s["search_m"],
                      map_offset_ne=s["map_offset_ne"], height_temps_c=s["height_temps_c"],
                      coarse_only=s["coarse_only"], no_fine=s["no_fine"], fine_stage=s["fine_stage"], trace=s["trace"],
                      map_cache=s["map_cache"], dem_gate="demgate" in steps, fallback_thr=s["fallback_thr"],
                      fallback_min_score=s["fallback_min_score"], fallback_gate=s["fallback_gate"],
                      coarse_temp_max=s["coarse_temp_max"], coarse_centre_temp=s["coarse_centre_temp"],
                      frame_time_limit_s=s["frame_time_limit_s"], coarse_feat=cfeat)
        wdir = os.path.join(models_dir, "high_alt", "weights")
        pre = Preprocessor(steps, weights_dir=wdir if os.path.isdir(wdir) else None) if steps else None
    rule = f"tile consensus >= {reject.threshold(s['reject_rule'], s['reject_thr']):.3g}" if s["reject_rule"] == "tile" \
        else s["reject_rule"]
    log(f"Locator: whole-area +-{s['area_radius_m']:g} m, top {s['topk']} | fine stage {loc.fine_stage} | height sweep "
        f"{'on' if loc.sweep else 'off'} | refusal {rule} | map cache {'on (verified)' if loc.map_cache else 'off'} | "
        f"DEM {dem or 'none'} | coarse features {'precomputed' if cfeat is not None else 'on the fly'} | preprocessing {','.join(steps) or 'none'} | fast {fast.tag()} | "
        f"device {torch.cuda.get_device_name(0) if cuda else 'CPU only (no CUDA device visible)'}")
    state = dict(loc=loc, pre=pre, steps=steps, dem=dem, cuda=cuda, settings=s, log=log, maps=maps,
                 cache_root=cache_root, prepared=prep, n=0)
    w = os.environ.get("HIGH_ALT_WARMUP", "auto").strip().lower()
    if w in ("1", "on", "true", "yes") or (w == "auto" and cuda):
        _warmup(state, log)
    else:
        log(f"warm-up off (HIGH_ALT_WARMUP={w}, CUDA {'yes' if cuda else 'no'})")
    log(f"load: {time.perf_counter() - t0:.1f} s")
    return state


def _run_frame(state, img, m):
    """Run the Preprocessor and the Locator on one decoded frame (the per-frame body of run_frame.py).

    Return (out dict, t_prep)."""
    tl = time.perf_counter()
    if state["pre"] is not None:
        img = state["pre"](img, m)
    t_prep = time.perf_counter() - tl
    return state["loc"].locate(img, m), t_prep


def _finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def localize_one(image_path, meta, state):
    """Localise one metadata row (dict of strings) and its image; return (lat, lon, confidence) or None (no_match)."""
    import cv2
    t0 = time.perf_counter()
    log = state["log"]
    m = meta_from_strings(meta)
    name = str(meta.get("filename", os.path.basename(image_path)))
    cuda = state["cuda"]
    t_prep = float("nan")
    with _quiet_stdout():
        if cuda:
            import torch
            torch.cuda.reset_peak_memory_stats()
        try:
            img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)        # Raw 16-bit, single channel
            if img is None:
                raise FileNotFoundError(f"cannot read {image_path}")
            o, t_prep = _run_frame(state, img, m)
        except Exception as e:  # noqa: BLE001  (unreadable image, pre-processing failure, CUDA OOM, map edge, missing field)
            log(f"ERROR on {name}: {type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")
            if cuda:
                import torch
                torch.cuda.empty_cache()
            o = dict(status="error", lat=float("nan"), lon=float("nan"), lat_answer=float("nan"),
                     lon_answer=float("nan"), refused=True, stage="error", error=f"{type(e).__name__}: {e}"[:300])
        finally:
            from high_alt.runner.pipeline import FLAT_CACHE
            FLAT_CACHE.reset()                     # Free the frame's cached arrays (it is reset per frame anyway)
    state["n"] += 1
    wall = time.perf_counter() - t0
    status = o.get("status")
    stat = o.get("tile_cons", float("nan"))
    peak = ""
    if cuda:
        import torch
        peak = f", gpu peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MB"
    detail = (f"tile_cons {stat:.3f} (n {o.get('tile_n', 0)}), score {o.get('score', float('nan')):.3f}, "
              f"height_T {o.get('height_T', float('nan'))}" if _finite(stat) else o.get("error", ""))
    def _s(k):
        v = o.get(k, float("nan"))
        return f"{v:.2f}" if _finite(v) else "-"
    timing = (f"{wall:.1f} s (prep {t_prep:.1f} s, locate {o.get('ms', float('nan')) / 1000:.1f} s"
              f"{', timeout after ' + o['timeout'] if o.get('timeout') else ''}{peak}) | split s: map {_s('t_map')} "
              f"feat {_s('t_feat')} coarse {_s('t_coarse')} fine {_s('t_fine')} sweep {_s('t_height')} "
              f"tile {_s('t_tile')} [coarse {o.get('coarse_src') or '-'}]")
    if status == "ok" and _finite(o.get("lat")) and _finite(o.get("lon")):
        conf = answer_confidence(o, (state.get("settings") or {}).get("confidence", False))
        log(f"{name}: ok {o['lat']:.7f} {o['lon']:.7f} conf {conf:.3f} | {detail} | {timing}")
        return float(o["lat"]), float(o["lon"]), conf
    would = (f"would-be answer {o['lat_answer']:.7f} {o['lon_answer']:.7f}"
             if _finite(o.get("lat_answer")) and _finite(o.get("lon_answer")) else "no would-be answer")
    log(f"{name}: {status} -> no_match | {would} | {detail} | {timing}")
    return None
