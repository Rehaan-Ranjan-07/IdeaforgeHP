"""Serve adapter of the high-altitude pipeline: load() once before READY, localize_one() once per metadata row.

Version 7.3.0 (2026-12-06)
7.3.0: setting `confidence` (OFF by default; HIGH_ALT_CONF=1 turns it on): the final_highalt v2 confidence of an answer,
P(within 2 PS sigma) = clip(tile_cons, 0.02, 0.99), capped at 0.5 for a fallback candidate (runner/confidence.py,
high_alt/CONFIDENCE.md). Off: the 7.2.0 value. Answers and refusals never change: only the number after `match`.
7.4.0: frame_time_limit_s 30.0 (was 25.0); coarse_precomputed OFF by default (features computed per frame; serve loads no
coarse_feat/ and logs no warning; HIGH_ALT_SETTINGS_JSON='{"coarse_precomputed": true}' for a dev run).
7.2.0: setting coarse_precomputed (ON by default until 7.4.0) (precomputed coarse map features, loaded and SHA-256 verified in load();
without them in the preprocess output serve logs a WARNING and computes the features on the fly);
the per-frame log line also gives the time split of the Locator (map read, map features, coarse, fine, height sweep, tile
vote) and where the coarse map features came from (coarse_src).
Target: Jetson Orin NX 16 GB (15 W), JetPack 6.x / L4T R36.4, Python 3.10.12, torch 2.8.0 (Jetson build, CUDA 12.6),
numpy 1.26.4, OpenCV 4.10.0.84, scipy 1.15.3, rasterio 1.4.4, pyproj 3.7.1. No pandas.

Replaces the batch loop of code_v7_fast/code/scripts/run_frame.py for the competition's `run serve` protocol
(team_kit/interface/SPEC.md sections 2-3): one image at a time, one metadata row of STRINGS per image.

    state = load()                                     # before READY (untimed, <= 10 min)
    fix = localize_one(image_path, meta, state)        # per row: (lat, lon, confidence) or None (= no_match)

load(map_dir, preprocess_dir, models_dir, log)
    1. logs high_alt.versions() and SETTINGS;
    2. high_alt.map_prep.prepare.ensure_prepared(map_dir, preprocess_dir, scratch_dir, verify=True, check_hashes=True)
       -> the map paths to open and the folder of the hashed map cache, from a valid /data/preprocess made from maps with
       the same SHA-256; missing or not matching raises (serve never builds map artefacts; GEOLOC_PREP_AT_SERVE=1, tests
       only, builds them into scratch_dir under /tmp), and pipeline_high answers no_match for every high-altitude frame;
    3. high_alt.map_prep.cache.set_cache_root(cache_root), then Locator(maps, map_cache=True, ...) = run_frame.py's
       Locator call with run_tile.sh's flags (SETTINGS below); the map cache is verified by SHA-256 there;
    4. DEM: <models_dir>/dem when it holds .tif/.tiff tiles (the same test as code_v7_fast/run.py find_dem). Without a
       DEM a WARNING is logged and the `demgate` step is dropped (v7's run.py behaviour): metadata altitude as the
       height, no terrain-following coarse bands, flat ground in the tilt refinement;
    5. Preprocessor(steps, weights_dir=<models_dir>/high_alt/weights if that folder exists, else image_proc's own
       resolution: $HIGH_ALT_WEIGHTS, /data/models/high_alt/weights, the repo copy);
    6. warm-up (on by default when CUDA is visible; env HIGH_ALT_WARMUP=1 forces it, 0 switches it off): one synthetic
       frame (seeded smooth noise, kit-like camera, map centre, alt 1000 m) through Preprocessor + Locator, so the first
       real frame does not pay the CUDA context / lazy kernel loading, cuFFT, cuDNN and Restormer initialisation inside
       its 30 s. It cannot change later answers: every per-frame cache is reset afterwards (FLAT_CACHE, the Locator's
       deadline and warning set, the map's level-usage counters; the CUDA caching allocator is emptied) and the
       Locator / Preprocessor / map / DEM keep no other state between frames (FLAT_CACHE is also reset at the start of
       every locate). Checked: identical RESULT lines with and without the warm-up.
    Also on CUDA: torch.backends.cuda.cufft_plan_cache.max_size = CUFFT_PLAN_CACHE (64). The map windows change size
    from frame to frame, so the default cache (4096 plans) would keep growing over a long run on the 16 GB shared-memory
    Orin; a re-created plan computes the same numbers.

localize_one(image_path, meta, state)
    meta is the row as a dict of strings. meta_from_strings() converts exactly the numeric columns the pipeline reads
    (NUMERIC_COLUMNS) the way pandas.read_csv did in v7: float of the text, pandas' NA tokens ('' 'nan' 'NA' 'NULL' ...)
    -> NaN, anything else unparseable kept as the string (as a one-row pandas column of that text would be). Checked
    bit for bit against v7's pandas 3.1.1 (correctly rounded, = Python float()); pandas 2.x's default C parser differs
    by 1 ULP on some inputs with >= 15 significant digits. v7 got int for "200"; every reader float()s it. filename
    and every other column stay strings. Angles reach the code exactly as written: pitch / roll in [0, 360) are NOT
    wrapped (v7 got 352.0 for "352" too; the attitude code handles it). Then the per-frame body of run_frame.py:
    cv2.imread(IMREAD_UNCHANGED) -> Preprocessor(img, meta) -> Locator.locate(img, meta), any exception = this frame
    only (torch.cuda.empty_cache() on CUDA, status "error"), the 25 s frame_time_limit inside the Locator (checked
    between stages; a frame past it is no_match or refused, never an unverified answer).
    status ok -> (lat, lon, confidence); refused / no_match / error (incl. a time-limit cut, column `timeout`) -> None,
    with the reason and the would-be answer (lat_answer / lon_answer) logged to stderr.
    Everything the pipeline prints goes to stderr (stdout is redirected while load / localize_one run), so stdout
    carries only the READY / RESULT lines of code/run.

Confidence (setting `confidence` off, the default) = tile consensus (`tile_cons`, clipped to [0, 1]): the share of the
3 x 3 tiles of the flattened photo that, each searched +-250 m on its own, land within 2 PS sigma of the answer. v7 computes it for every answered frame (it IS the
refusal statistic of the tile rule, so an answered frame has >= 5/9), it is a calibrated agreement fraction rather than
a raw correlation (the fine CFOG score is in [-1, 1] and not comparable across terrain), and on the dev sets right
answers had a median of ~0.89 and wrong ones ~0.1-0.2 (code_v7_fast README_CACHE.md). The scoring does not use it.
With `confidence` on (7.3.0, HIGH_ALT_CONF=1): runner.confidence.of_values(tile_cons, answer_rank) = clip(tile_cons, 0.02,
0.99), at most 0.5 when the answer came from coarse rank 2..topk (cand_fallback, on in SETTINGS); calibration audit in
high_alt/CONFIDENCE.md.

SETTINGS (the one place; = code_v7_fast/run_tile.sh with FAST=all and every other scripts/run_frame.py default):
    fast                 "all,-prefetch,cand_fallback"
                                          run_tile.sh FAST=all; `prefetch` is the only flag that acts outside the package
                                          (run_frame.py reads frame k+1 in a thread while frame k is matched; answers
                                          unchanged). Serve gets one image at a time, so it is switched off explicitly.
                                          cand_fallback / fallback_quick_vote are opt-in and NOT part of "all";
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
    frame_time_limit_s   30.0             9.1.0: 30 s, the protocol's limit per row (was 25.0, run_frame's default); checked between stages
    trace                False            run_tile.sh writes --trace; it only adds a JSON log column (never an answer),
                                          so serve leaves it off
    coarse_precomputed   False            7.2.0 (OFF again since 7.4.0: the coarse map features are computed per frame): the coarse search crops the precomputed map features
                                          (<preprocess>/high_alt/coarse_feat/, map_prep/coarse_feat.py) instead of reading
                                          the +-5 km map window and computing its features every frame. Orin Nano, 50 dev
                                          frames >= 500 m: -0.89 s per frame, answers move by a median of 0.5 m (max 5.9 m),
                                          error vs the truth unchanged. Off for a dev run with
                                          HIGH_ALT_SETTINGS_JSON='{"coarse_precomputed": false}'.
    confidence           False            7.3.0: the final_highalt v2 confidence (runner/confidence.py) instead of the
                                          plain tile consensus as the RESULT confidence. OFF by default; env
                                          HIGH_ALT_CONF=1 turns it on (0 forces it off). Never changes an answer.
    The Locator's own defaults (max_off_nadir_deg 60, refine True) are not passed, as in run_frame.py.

Environment (local testing; the defaults are the container paths):
    GEOLOC_MAP_DIR (/data/map), GEOLOC_PREPROCESS_DIR (/data/preprocess), GEOLOC_MODELS_DIR (/data/models),
    GEOLOC_SCRATCH_DIR (/tmp/high_alt_prep), HIGH_ALT_WARMUP (auto|0|1), PPT_DEVICE=cpu (force CPU, v7's switch).
    HIGH_ALT_CONF=1|0: setting `confidence` on / off (default off).
    HIGH_ALT_SETTINGS_JSON: a JSON object merged over SETTINGS, for CPU equivalence tests only (logged as a WARNING;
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

__version__ = "7.3.0"

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")        # as run_tile.sh (only matters where two OpenMP runtimes load)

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

# metadata columns the pipeline reads as numbers (runner/locate.py, image_proc/photo/camera.py camera_from_meta,
# image_proc/tirpp/geometry.py Camera.from_metadata_row); every other column stays a string
NUMERIC_COLUMNS = ("lat_sc", "lon_sc", "alt", "alt_takeoff_pt_dem", "yaw", "pitch", "roll", "cam_fx", "cam_fy", "cam_cx",
                   "cam_cy", "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2")
# pandas.read_csv default na_values (pandas 2.x/3.x): these texts become NaN
PANDAS_NA = frozenset(("", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>",
                       "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null"))
CUFFT_PLAN_CACHE = 64
_DEM_EXT = (".tif", ".tiff")


def _log_stderr(msg):
    print(f"[high_alt] {msg}", file=sys.stderr, flush=True)


@contextlib.contextmanager
def _quiet_stdout():
    """The pipeline prints its notes with print(); stdout belongs to the protocol, so send them to stderr."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


def settings():
    """SETTINGS, with HIGH_ALT_SETTINGS_JSON merged over it (tests only)."""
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
    if conf:                                                     # 7.3.0: the confidence switch (no answer depends on it)
        if conf not in ("0", "1"):
            raise ValueError(f"HIGH_ALT_CONF={conf!r}: expected 0 or 1")
        s["confidence"] = conf == "1"
    return s


def answer_confidence(o, on):
    """Confidence printed after `match` for an answered row o of Locator.locate(). on (setting `confidence`, off by default):
    runner.confidence.of_values (final_highalt v2); off: the tile consensus clipped to [0, 1] (7.2.0)."""
    stat = o.get("tile_cons", float("nan"))
    if on:
        from high_alt.runner import confidence
        rank = o.get("answer_rank", 1)
        return confidence.of_values(stat, rank if _finite(rank) else 1)
    return min(1.0, max(0.0, float(stat) if _finite(stat) else 0.0))


def _to_number(v):
    """One metadata value -> float as pandas.read_csv gives it for a one-row CSV (NaN for pandas' NA tokens); text that
    is not a number is returned unchanged (pandas would keep it as a string too)."""
    if not isinstance(v, str):
        return float(v) if isinstance(v, (int, float)) else v
    if v in PANDAS_NA:                 # exact tokens only: pandas keeps "  " as text
        return float("nan")
    s = v.strip()
    if "_" in s:                       # Python's float() accepts "1_000", pandas does not
        return v
    try:
        return float(s)
    except ValueError:
        return v


def meta_from_strings(meta):
    """The metadata row (dict of strings, code/run) -> the dict the pipeline gets: NUMERIC_COLUMNS as floats (see
    _to_number), every other column (filename, ...) unchanged. Missing columns stay missing (as in v7)."""
    return {k: (_to_number(v) if k in NUMERIC_COLUMNS else v) for k, v in meta.items()}


def find_dem(models_dir):
    """<models_dir>/dem if it holds elevation tiles (.tif/.tiff anywhere below it), else None (code_v7_fast/run.py)."""
    d = os.path.join(models_dir, "dem")
    if not os.path.isdir(d):
        return None
    for _root, _dirs, files in os.walk(d, followlinks=True):
        if any(os.path.splitext(f)[1].lower() in _DEM_EXT for f in files):
            return d
    return None


def _map_centre_latlon(raster):
    """(lat, lon) of the centre of the first map file (warm-up position)."""
    from pyproj import Transformer
    ds = raster.parts[0].ds if hasattr(raster, "parts") else raster.ds
    b = ds.bounds
    x, y = (b.left + b.right) / 2.0, (b.bottom + b.top) / 2.0
    lon, lat = Transformer.from_crs(ds.crs, "EPSG:4326", always_xy=True).transform(x, y)
    return float(lat), float(lon)


def _reset_frame_state(state):
    """Per-frame caches back to the state after load (between frames, after the warm-up)."""
    from high_alt.runner.pipeline import FLAT_CACHE
    FLAT_CACHE.reset()
    loc = state["loc"]
    loc._deadline = None
    loc.map.level_usage(reset=True)
    if state["cuda"]:
        import torch
        torch.cuda.empty_cache()


def _warmup(state, log):
    """One synthetic frame through the whole per-frame path (GPU initialisation before READY); see the module doc."""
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
        state["loc"]._warned.clear()            # real frames log their own warnings
        _reset_frame_state(state)
        if state["cuda"]:
            import torch
            torch.cuda.reset_peak_memory_stats()


def load(map_dir=MAP_DIR, preprocess_dir=PREPROCESS_DIR, models_dir=MODELS_DIR, log=_log_stderr):
    """Everything that is done once, before READY. Returns the state for localize_one()."""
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
        # verify=True: SHA-256 of maps + copies (a mismatch raises: no build at serve); check_hashes=True:
        # the source maps must also match the manifest's SHA-256, not only path + size
        prep = ensure_prepared(map_dir=map_dir, preprocess_dir=preprocess_dir, scratch_dir=SCRATCH_DIR, log=log,
                               verify=True, check_hashes=True)
        maps, cache_root = list(prep["maps"]), prep["cache_root"]
        log(f"maps: {maps} | map cache: {cache_root}")
        map_cache.set_cache_root(cache_root)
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
    """Preprocessor + Locator on one decoded frame (the per-frame body of run_frame.py). Returns (out dict, t_prep)."""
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
    """One metadata row (dict of strings) + its image -> (lat, lon, confidence) or None (no_match)."""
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
            img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)        # raw 16-bit, single channel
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
            FLAT_CACHE.reset()                     # free the frame's cached arrays (it is reset per frame anyway)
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
