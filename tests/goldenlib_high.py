"""Seeded inputs and the CPU-only functions of the high-altitude code (code/pipelines/high_alt) that decide answers, for the golden
(characterisation) tests in tests/golden_test_high_alt.py.

Same method as tests/goldenlib.py (low altitude): each `case_<area>(M)` takes a namespace `M` holding the modules under test and returns a
JSON-able dict. The goldens in tests/golden/highalt/ are that dict produced once from the ORIGINAL high-altitude source package (see
tests/golden/highalt/README.md); the tests run the same inputs through the code in this repository and compare. scripts/update_golden.py
regenerates them from the current repository code.

What it needs: numpy, OpenCV, scipy, pyproj and rasterio (all pinned in requirements-ci.txt). Not torch, not weights, not a GPU, not the real
map or real frames: every input is a seeded synthetic array or a tiny synthetic GeoTIFF written to a temporary folder. The whole per-frame
Locator runs on the CPU on a small synthetic scene (the coarse search takes its CPU path when there is no CUDA, the same maths).

Module names: the modules are imported as pipelines.high_alt.ppt.*; when the goldens were made, that package name pointed to a copy of the
original package (the same files, see the README), so the same case code ran against both.

This file is deliberately not a test module (pytest.ini collects golden_test_*.py).
"""
import atexit
import contextlib
import importlib
import inspect
import json
import math
import platform
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import goldenlib as G

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code"
HIGH = G.GOLDEN / "highalt"

# the Locator runs are compared a little looser: a few columns are rounded to 4 decimals (scores) or 7 (degrees) by the code itself
LOCATE_RTOL, LOCATE_ATOL = 1e-4, 3e-4

# The goldens were made on x86_64 and are exact there (CI). On another machine (the Jetson Orin, aarch64) OpenCV's SIMD paths and the FFT/BLAS
# round differently, so the float telemetry of the cases below drifts by a few units in its last kept digit (measured on the Orin NX: tile-vote
# offsets rounded to 0.1 m flip by 0.1, scores rounded to 3 decimals by up to 0.008, CFOG/MIND channel means near zero by ~3e-6, crop and re-check
# distances by a few cm). Off x86_64 those cases compare floats with the tolerance below. Integers, strings and booleans (the answer, refusal,
# stage, rule, counts) stay exact on every platform, and x86_64 (CI) keeps the tolerances above.
CROSS_PLATFORM = {"cfog", "locate_plain", "locate_noflags", "locate_refused", "locate_dem", "locate_no_match", "tiles"}
PLATFORM_RTOL, PLATFORM_ATOL = 1e-2, 0.15


# ------------------------------------------------------------------------------------------------ module namespace
def load_mods():
    """The modules under test, imported as pipelines.high_alt.ppt.* from whatever sys.path provides (this repository, or the scratch copy of the
    original package the goldens were made from)."""
    for p in (str(CODE), str(ROOT / "tests" / "high_alt")):
        if p not in sys.path:
            sys.path.insert(0, p)
    P = "pipelines.high_alt.ppt."
    mods = {n: importlib.import_module(P + p) for n, p in dict(
        fast="fast", scoring="scoring", dense="matching.dense", descriptors="matching.descriptors", camera="photo.camera",
        geometry="photo.geometry", rectify="photo.rectify", refine="photo.refine", geo="maps.geo", dem="maps.dem",
        dem_gate="maps.dem_gate", area="search.area", locate="search.locate", pipeline="search.pipeline", reject="search.reject",
        tiles="search.tiles").items()}
    ns = SimpleNamespace(**mods)
    ns.synth = importlib.import_module("_synth")
    ns.cache_build = _cache_build_repo
    return ns


repo_mods = load_mods


def _cache_build_repo(map_path, workdir):
    """Build the pre-shrunk map copies of one map; returns the manifest dict and {k: copy path}. (The original wrote them beside the map; the
    repository writes them below the preprocess folder, so the destination is the one thing that differs.)"""
    from map_prep import highalt_map_cache as hc
    d = Path(workdir) / "mapcache"
    man = hc.build(map_path, log=lambda *_: None, cache_dir=d)
    return man, hc.paths_for(map_path, d)[2], hc


# ------------------------------------------------------------------------------------------------ small helpers
def _tmp():
    d = tempfile.mkdtemp(prefix="highalt_golden_")
    atexit.register(shutil.rmtree, d, ignore_errors=True)
    return Path(d)


@contextlib.contextmanager
def _flags(M, spec):
    """fast flags set for the length of the block, the previous ones restored (module state is the package's, not ours to leave changed)."""
    old = dict(M.fast.ON)
    M.fast.set_flags(spec)
    try:
        yield
    finally:
        M.fast.ON.clear()
        M.fast.ON.update(old)


@contextlib.contextmanager
def _edge(M, ksize):
    M.dense.set_edge(ksize=ksize)
    try:
        yield
    finally:
        M.dense.reset_edge()


def _s(a, target=300):
    """goldenlib.summ with the sample thinned to about `target` values, so the golden files stay small (sum and sum of squares still move with
    any change of the array)."""
    a = np.asarray(a)
    return G.summ(a, step=max(1, a.size // target))


def _norm01(a):
    a = np.asarray(a, np.float32)
    return ((a - a.min()) / max(float(a.max() - a.min()), 1e-6)).astype(np.float32)


def _structured(rng, h, w, sigma=2.0):
    """A smooth random field with a few rectangles: gradients in every direction, like an aerial picture."""
    a = G.smooth(rng, h, w, sigma)
    a = _norm01(a)
    for _ in range(5):
        y, x = int(rng.integers(0, h - 12)), int(rng.integers(0, w - 12))
        a[y:y + int(rng.integers(6, 30)), x:x + int(rng.integers(6, 30))] += float(rng.uniform(-0.4, 0.4))
    return np.clip(a, 0, 1).astype(np.float32)


# ------------------------------------------------------------------------------------------------ constants
def _defaults(fn):
    return {k: (list(v.default) if isinstance(v.default, tuple) else v.default) for k, v in inspect.signature(fn).parameters.items()
            if v.default is not inspect.Parameter.empty and (v.default is None or isinstance(v.default, (bool, int, float, str, tuple)))}


def _locator_settings(M):
    """What Locator.__init__ derives from its arguments (the validated settings: constants.json's run_tile_sh + run_frame_defaults)."""
    tmp = _tmp()
    _write_tif(tmp / "m.tif", np.full((40, 40), 7, np.uint8), 1.0)
    loc = M.locate.Locator([str(tmp / "m.tif")], area_radius_m=5000.0, topk=4, area_pool=2, edge_ksize=3, reject_rule="tile",
                           height_temps_c=(10.0, 20.0, 30.0, 40.0, 50.0), fine_stage=None, map_cache=False, fallback_min_score=0.1,
                           fallback_gate=2 / 9)
    out = dict(fine_kw=loc.fine_kw, coarse_kw=loc.coarse_kw, near_kw=loc.near_kw, sweep=loc.sweep, height_temps=loc.height_temps, mo=loc.mo,
               refine=loc.refine, search_m=loc.search_m, off=loc.off, fine_stage=loc.fine_stage, edge=loc.edge_cfg, reject=[loc.reject_rule, loc.reject_thr],
               fallback=[loc.fallback_thr, loc.fallback_min_score, loc.fallback_gate], dem_gate=loc.dem_gate, topk=loc.topk, radius=loc.area_radius_m)
    M.dense.reset_edge()
    return out


def case_constants(M):
    sig = inspect.signature(M.locate.Locator.__init__)
    defaults = {k: v.default for k, v in sig.parameters.items() if v.default is not inspect.Parameter.empty}
    return dict(
        tiles=dict(TILE_GRID=M.tiles.TILE_GRID, TILE_FRAC=M.tiles.TILE_FRAC, TILE_SEARCH_SIGMA=M.tiles.TILE_SEARCH_SIGMA,
                   TILE_TOL_SIGMA=M.tiles.TILE_TOL_SIGMA),
        area=dict(RECHECK_SIGMA=M.area.RECHECK_SIGMA, FINE_SIGMA=M.area.FINE_SIGMA, CROP_SIGMA=M.area.CROP_SIGMA,
                  FINE_ROTATIONS=M.area.FINE_ROTATIONS, AREA_COARSE_ROTATIONS=M.area.AREA_COARSE_ROTATIONS,
                  FINE_WINDOW_M=M.area.FINE_WINDOW_M, RECHECK_MARGIN=M.area.RECHECK_MARGIN,
                  LEGACY_RECHECK_MARGIN=M.area.LEGACY_RECHECK_MARGIN, ROTATIONS_WIDE=M.area.ROTATIONS_WIDE),
        locate=dict(HEIGHT_TEMPS_C=M.locate.HEIGHT_TEMPS_C, R_BC_PS=M.locate.R_BC_PS.tolist(), defaults=defaults),
        reject=dict(THRESHOLDS=M.reject.THRESHOLDS, RULES=M.reject.RULES, COARSE_RULES=M.reject.COARSE_RULES,
                    DEFAULT_RULE=M.reject.DEFAULT_RULE),
        scoring=dict(POINT_BANDS=M.scoring.POINT_BANDS, WRONG_POINTS=M.scoring.WRONG_POINTS),
        fast=dict(FLAGS=M.fast.FLAGS, EXACT=M.fast.EXACT, OPT_IN=M.fast.OPT_IN),
        dense=dict(EDGE_DEFAULT=M.dense.EDGE_DEFAULT),
        geometry=dict(R_BC_PS=M.geometry.R_BC_PS.tolist()),
        signature_defaults={n: _defaults(f) for n, f in dict(
            localize_dense=M.pipeline.localize_dense, refine_answer=M.pipeline._refine_answer, refine_pose=M.refine.refine_pose,
            match_translation=M.dense.match_translation, match_dense=M.dense.match_dense, crop_consistency=M.dense.crop_consistency,
            block_matches=M.dense.block_matches, area_fine=M.area.area_fine, area_coarse=M.area.area_coarse, coarse_search=M.area.coarse_search,
            recheck=M.area._recheck, tile_votes=M.tiles.tile_votes, answer_consensus=M.tiles.answer_consensus,
            coarse_consensus=M.tiles.coarse_consensus, recheck_decision=M.area.recheck_decision, footprint_window=M.rectify.footprint_window,
            rectify=M.rectify.rectify, cfog=M.dense.cfog).items()},
        locator_settings=_locator_settings(M),
    )


# ------------------------------------------------------------------------------------------------ scoring bands
def case_scoring(M):
    sc = M.scoring
    hs = [0.0, 50.0, 99.9, 100.0, 100.1, 250.0, 499.9, 500.0, 800.0, 1500.0, 2000.0, -5.0]
    fs = [150.0, 200.0, 400.0, 812.5]
    out = dict(sigma=[[float(sc.ps_sigma(h, f)) for f in fs] for h in hs],
               sigma_vec=sc.ps_sigma(np.array(hs), 400.0).tolist(),
               sigma_vec_f=sc.ps_sigma(800.0, np.array(fs)).tolist())
    pts = {}
    for sigma in (8.0, 9.4, 23.0):
        row = []
        for k in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
            for d in (-1e-6, 0.0, 1e-6):
                e = k * sigma * (1 + d)
                row.append([e, float(sc.ps_points(e, sigma))])
        pts[str(sigma)] = row
    out["points"] = pts
    errs = np.array([0.0, 5.0, 8.0, 17.0, 40.0, 70.0, 150.0, np.nan, np.inf, 1e9, 9.4 * 2, 9.4 * 4])
    out["points_vec"] = sc.ps_points(errs, 9.4).tolist()
    out["points_vec_sigma"] = sc.ps_points(errs, np.linspace(8, 30, errs.size)).tolist()
    out["accuracy"] = [sc.accuracy_score([10, 6, 3, 0, -20, 0]), sc.accuracy_score([]), sc.accuracy_score([-20, -20, 10]),
                       sc.accuracy_score(np.full(7, 10.0))]
    lat, lon = np.array([19.1, 19.1, np.nan, 20.0]), np.array([73.1, 73.1005, 73.0, np.nan])
    out["error_m"] = sc.error_m(lat, lon, np.array([19.1, 19.1, 19.0, 20.0]), np.array([73.1, 73.1, 73.0, 73.0])).tolist()
    return out


# ------------------------------------------------------------------------------------------------ refusal rule
def case_reject(M):
    r = M.reject
    out = {}
    out["coarse_stat"] = {f"{rule}|{i}": G.attempt(r.coarse_stat, s, rule) for rule in r.RULES + ("bogus",)
                          for i, s in enumerate(([0.9, 0.5, 0.3, 0.1], [0.5, 0.9], [0.4], [], [0.0, 0.0], [-0.2, -0.5],
                                                 [np.nan, 0.6, 0.3], [0.3, 0.3, 0.3], [0.61, 0.5]))}
    out["threshold"] = [G.attempt(r.threshold, rule, thr) for rule in r.RULES + ("bogus",) for thr in (None, 0.3)]
    vals = [0.0, 1 / 9, 2 / 9, 3 / 9, 4 / 9 - 1e-6, 4 / 9 - 1e-9, 4 / 9, 4 / 9 + 1e-9, 5 / 9, 1.0, float("nan"), -1.0]
    out["refuse_tile"] = [[v, r.refuse(v, "tile")] for v in vals]
    out["refuse_tile_thr"] = [[v, r.refuse(v, "tile", 0.5)] for v in vals]
    out["refuse_gap"] = [[rule, v, r.refuse(v, rule)] for rule, vs in (("relgap", (0.2, 0.227, 0.2271, 0.5)), ("absgap", (0.02, 0.023, 0.0231)),
                                                                          ("off", (-1.0, 0.0, 9.0))) for v in vs]
    out["decide_tile"] = [r.decide(v, "tile") for v in (0.5, 4 / 9, 3 / 9, float("nan"), 0.0)]
    out["decide_tile_nonscalar"] = r.decide([0.5, 0.4], "tile")
    out["decide_gap"] = [r.decide(s, rule, thr) for rule in ("relgap", "absgap", "off") for s, thr in (([0.9, 0.5, 0.1], None), ([0.5, 0.45], None),
                                                                                                       ([0.5, 0.45], 0.05), ([], None))]
    out["decide_bad"] = G.attempt(r.decide, [0.5], "nope")
    return out


# ------------------------------------------------------------------------------------------------ fast flags
def case_fast(M):
    f = M.fast
    specs = ["none", "exact", "all", "all,cand_fallback,fallback_quick_vote", "all,-sweep_narrow", "cand_fallback", "exact,-tmpl_cache", "",
             None, "  ALL , -Prefetch ", "-all", "all,-all", "sweep_hill,tile_reanchor", "bogus", "all,-bogus", "exact,cand_fallback,-batch_tiles"]
    out = {"parse": {str(s): G.attempt(f.parse, s) for s in specs}}
    old = dict(f.ON)
    try:
        tags = {}
        for s in ("none", "all", "all,cand_fallback,fallback_quick_vote", "exact"):
            tags[s] = [f.set_flags(s), f.tag()]
    finally:
        f.ON.clear()
        f.ON.update(old)
    out["set_and_tag"] = tags
    return out


# ------------------------------------------------------------------------------------------------ area helpers
def case_area_helpers(M):
    a, L = M.area, M.locate
    rng = np.random.default_rng(61)
    out = {}
    out["height_factor"] = [[T, z, L.height_factor(T, z)] for T in (-10, 0, 10, 15, 20, 30, 40, 50) for z in (0.0, 100.0, 500.0, 1500.0)]
    out["height_factor_default_z"] = [L.height_factor(T) for T in (10, 20, 30, 40, 50)]
    out["scale_bands"] = [
        a.scale_bands(np.array(h, float), tol, unc, mb, ref).tolist() for h, tol, unc, mb, ref in (
            ([590, 600, 610, 650, 700], 0.02, 0.03, 4, 600.0), ([600.0] * 50, 0.01, 0.02, 4, None), ([300, 900], 0.03, 0.05, 2, 500.0),
            ([np.nan, np.nan], 0.02, 0.03, 4, 500.0), ([np.nan], 0.02, 0.03, 4, None), (list(np.linspace(450, 750, 200)), 0.015, 0.025, 6, 600.0),
            ([600, 601], 0.05, 0.06, 1, 600.0))]
    peaks = []
    for k, nms in ((4, 5), (6, 3), (3, 12), (10, 2)):
        s = G.smooth(rng, 70, 90, 2.0) * 2 - 1
        s[5, 5] = np.nan if k == 6 else s[5, 5]
        peaks.append(a.top_peaks(np.where(np.isnan(s), -1.0, s), k, nms))
    peaks.append(a.top_peaks(np.full((10, 10), -0.7), 3, 2))
    for v in (-0.4, -0.5, -0.5000001, -0.45):
        sm = np.full((9, 9), -1.0)
        sm[4, 4] = v
        peaks.append(a.top_peaks(sm, 3, 2))
    out["top_peaks"] = peaks
    base = [0.30, 0.25, 12.0, 11.0, 5.0, 0.10, 30.0]
    dec = []
    for win in (0.30, 0.25):
        for rc in (0.40, 0.30, 0.20, float("nan"), 0.0999):
            for dist in (3.0, 11.0, 12.0, 12.0001, 40.0, float("nan")):
                for crop in (5.0, 29.9, 30.0, 30.1, float("inf")):
                    dec.append([win, rc, dist, crop, [bool(x) if isinstance(x, (bool, np.bool_)) else x
                                                      for x in a.recheck_decision(win, rc, dist, 12.0, crop, 0.10, 30.0)]])
    out["recheck_decision"] = dec
    out["recheck_margin"] = [list(a.recheck_decision(0.3, 0.31, 40.0, 12.0, 5.0, 0.1, 30.0, margin=m)) for m in (0.0, 0.005, 0.01, 0.03)]
    q = G.smooth(rng, 40, 48, 1.0)
    qm = np.ones((40, 48), bool)
    qm[:5, :] = False
    outs = []
    for factor in (1.0, 0.5, 0.37, 1.0000001):
        qq, mm, u = a.shrink(q, qm, [20.0, 18.0], factor)
        outs.append([_s(qq), _s(mm.astype(np.uint8)), u.tolist()])
    out["shrink"] = outs
    out["gauss1d"] = [a._gauss1d(s).tolist() for s in (1.0, 2.5)]
    out["features_cpu"] = _s(M.area.features(q, qm))
    return out


# ------------------------------------------------------------------------------------------------ CFOG, descriptors
def case_cfog(M):
    d = M.dense
    rng = np.random.default_rng(71)
    a = _structured(rng, 52, 60)
    mask = np.ones(a.shape, bool)
    mask[:6, :] = False
    mask[:, 50:] = False
    out = {}
    out["edge_default"] = [d.EDGE_DEFAULT, d.edge_tag(), d.edge_support_px(), d.edge_support_px(1.0, 3.0)]
    out["deriv_kernels"] = {str(k): [[x.tolist() for x in p] for p in d.deriv_kernels(k)] for k in (3, 5)}
    out["fast_len"] = [d.fast_len(n) for n in (1, 7, 11, 13, 17, 97, 101, 121, 127, 211, 1023, 1031)]
    cases = {}
    for ks in (3, 5):
        with _edge(M, ks):
            for name, kw in (("default", {}), ("orient6", dict(n_orient=6)), ("sg2", dict(sigma_grad=2.0, sigma_space=1.5))):
                cases[f"k{ks}|{name}|mask"] = _s(d.cfog(a, mask, **kw))
                cases[f"k{ks}|{name}|nomask"] = _s(d.cfog(a, None, **kw))
            cases[f"k{ks}|u8"] = _s(d.cfog((a * 255).astype(np.uint8), mask))
            cases[f"k{ks}|colour"] = _s(d.cfog(np.dstack([a, a * 0.5, a * 0.2]), mask))
            cases[f"k{ks}|emptymask"] = _s(d.cfog(a, np.zeros(a.shape, bool)))
    out["cfog"] = cases
    out["set_edge"] = [G.attempt(d.set_edge, k) for k in (3, 5, None, 4, 7)] + [d.reset_edge()]
    ch = d._orient_channels(cv2.GaussianBlur(a, (0, 0), 1.0), 1.0, 9, 3)
    out["orient_channels"] = _s(ch)
    desc = {}
    from_mask = mask
    for name in ("mind", "lss", "pc"):
        f = M.descriptors.DESCRIPTORS[name]
        desc[name] = _s(f(a, from_mask))
        desc[name + "|nomask"] = _s(f(a, None))
    out["descriptors"] = desc
    out["prep"] = _s(M.descriptors._prep(a, mask))
    out["shift"] = [_s(M.descriptors._shift(a[:9, :9], dy, dx)) for dy, dx in ((0, 0), (1, -2), (-2, 2))]
    return out


# ------------------------------------------------------------------------------------------------ dense matching
def _dense_scene(seed=81):
    rng = np.random.default_rng(seed)
    ref = _structured(rng, 124, 150, 2.5)
    rmask = np.ones(ref.shape, bool)
    rmask[:, 140:] = False
    q = ref[30:94, 40:104].copy() + rng.normal(0, 0.01, (64, 64)).astype(np.float32)
    qm = np.ones(q.shape, bool)
    qm[:4, :] = False
    yy, xx = np.mgrid[0:64, 0:64]
    qm &= ((yy - 31.5) ** 2 + (xx - 31.5) ** 2) <= 31.0 ** 2
    return ref, rmask, q, qm


def _drop(d, *keys):
    return {k: v for k, v in d.items() if k not in keys}


def case_dense(M):
    d = M.dense
    ref, rmask, q, qm = _dense_scene()
    out = {}
    m = d.match_translation(q, qm, ref, rmask, min_overlap=0.85)
    out["translation"] = dict(_drop(m, "score_map"), score_map=_s(m["score_map"]))
    m2 = d.match_translation(q, qm, ref, rmask, min_overlap=0.5, exclude_px=4, ref_blur=1.0)
    out["translation_blur"] = dict(_drop(m2, "score_map"), score_map=_s(m2["score_map"]))
    out["translation_none"] = [d.match_translation(q, np.zeros_like(qm), ref, rmask) is None,
                               d.match_translation(q, qm, ref[:20], rmask[:20]) is None,
                               d.match_translation(q, qm, ref, np.zeros_like(rmask)) is None]
    rf = d.RefFFT(d.cfog(ref, rmask), rmask)
    out["reffft"] = dict(H=rf.H, W=rf.W, P=list(rf.P), n_r=rf.n_r, C=rf.C, dev=rf.dev)
    # the same template with a reused map FFT: same numbers
    m3 = d.match_translation(q, qm, None, None, Qdesc=d.cfog(q, qm), ref_fft=rf, min_overlap=0.85)
    out["translation_reuse"] = _drop(m3, "score_map")
    # turned and scaled frame
    A = cv2.getRotationMatrix2D((31.5, 31.5), 4.0, 1.0)
    qt = cv2.warpAffine(q, A, (64, 64), flags=cv2.INTER_LINEAR)
    qtm = cv2.warpAffine(qm.astype(np.uint8), A, (64, 64), flags=cv2.INTER_NEAREST) > 0
    out["turn"] = [_s(d._turn(q, qm, (31.5, 31.5), r, s)[0]) for r, s in ((0.0, 1.0), (3.0, 1.0), (-4.0, 1.02))]
    out["turn_mask"] = [_s(d._turn(q, qm, (31.5, 31.5), r, s)[1].astype(np.uint8)) for r, s in ((3.0, 1.0), (-4.0, 1.02))]
    best = None
    for search, rots in (("grid", (-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0)), ("c2f", tuple(float(v) for v in range(-10, 11, 2)))):
        b = d.match_dense(qt, qtm, ref, rmask, (31.5, 31.5), rots, (0.98, 1.0, 1.02), search=search, min_overlap=0.7)
        out[f"dense_{search}"] = dict(_drop(b, "score_map", "_turned", "tries"), tries=b["tries"], n_tries=len(b["tries"]),
                                      score_map=_s(b["score_map"]))
        if search == "grid":
            best = b
    out["dense_deadline_past"] = _drop(d.match_dense(qt, qtm, ref, rmask, (31.5, 31.5), (0.0, 2.0, 4.0), (1.0,), deadline=0.0, min_overlap=0.7),
                                       "score_map", "_turned")
    out["dense_bad_search"] = G.attempt(d.match_dense, qt, qtm, ref, rmask, (31.5, 31.5), (0.0,), (1.0,), "bogus")
    out["dense_empty"] = d.match_dense(qt, np.zeros_like(qtm), ref, rmask, (31.5, 31.5)) is None
    # the walk order of the coarse-to-fine search, on a synthetic score surface
    seen = []

    def score_of(i, j):
        seen.append((i, j))
        return -((i - 6) ** 2 + 0.5 * (j - 2) ** 2) + 0.01 * i
    d._c2f_order([float(v) for v in range(-10, 11, 2)], [0.96, 0.98, 1.0, 1.02, 1.04], score_of)
    out["c2f_order"] = seen
    out["c2f_order_flat"] = (lambda s: (d._c2f_order([0.0, 1.0, 2.0], [1.0], lambda i, j: s.append((i, j)) or 0.5), s)[1])([])
    out["crop"] = list(d.crop_consistency(qt, qtm, ref, rmask, (31.5, 31.5), best))
    fl, rp = d.block_matches(qt, qtm, ref, rmask, (31.5, 31.5), best)
    out["blocks"] = dict(n=len(fl), flat=_s(fl), ref=_s(rp))
    out["block_vote"] = [_vote(d, M.descriptors, qt, qtm, ref, rmask, best, sp) for sp in (None, 12)]
    return out


def _vote(d, desc, q, qm, ref, rmask, best, search_px):
    return desc.block_vote(q, qm, ref, rmask, best, grid=4, frac=0.5, search_px=search_px, tol_px=3.0, min_score=0.0)


# ------------------------------------------------------------------------------------------------ camera, rectify, refinement
def _cams(M):
    C = M.camera.Camera
    return {
        "pinhole": C(320, 256, 400.0, 400.0, 159.5, 127.5, (0.0, 0.0, 0.0, 0.0, 0.0), "pinhole"),
        "radtan": C(320, 256, 380.0, 385.0, 158.0, 128.0, (-0.21, 0.05, 0.001, -0.0008, 0.002), "pinhole"),
        "fisheye": C(320, 256, 200.0, 200.0, 159.5, 127.5, (0.01, -0.002, 0.0, 0.0), "fisheye"),
    }


def case_photo(M):
    cm, g, rc = M.camera, M.geometry, M.rectify
    out = {}
    uv = np.array([[0.0, 0.0], [159.5, 127.5], [319.0, 255.0], [10.5, 240.25], [300.0, 20.0]])
    cams = _cams(M)
    cd = {}
    for name, cam in cams.items():
        rays = cam.unproject(uv)
        px, ok = cam.project(rays)
        cd[name] = dict(K=cam.K.tolist(), D=cam.D.tolist(), has_distortion=cam.has_distortion, is_ideal=cam.is_ideal, hfov=cam.hfov_deg(),
                        max_valid_radius=cam.max_valid_radius if cam.max_valid_radius != float("inf") else "inf", rays=rays.tolist(),
                        reproject=px.tolist(), ok=ok.tolist(),
                        behind=[v.tolist() for v in cam.project(np.array([[0.1, 0.1, -1.0], [0.0, 0.0, 1.0], [5.0, 0.0, 1.0]]))],
                        in_image=cam.in_image(px, 2.0).tolist(), scaled=cam.scaled(0.5, 0.75).__dict__ | {"dist": list(cam.dist)},
                        cropped=cam.cropped(10, 20, 100, 90).__dict__ | {"dist": list(cam.dist)})
    out["cameras"] = cd
    meta_cases = [dict(cam_fx=400.0, cam_fy=401.0, cam_cx=159.5, cam_cy=127.5, cam_k1=-0.1, cam_k2=0.02, cam_k3=0.001, cam_p1=0.0003, cam_p2=-0.0002),
                  dict(cam_fx=400.0, cam_fy=400.0, cam_cx=159.5, cam_cy=127.5, cam_k1=float("nan"), cam_k2=None),
                  dict(cam_fx="oops", cam_fy=300.0), {}]
    out["camera_from_meta"] = [{k: (list(v) if isinstance(v, tuple) else v) for k, v in cm.camera_from_meta(m, 320, 256).__dict__.items()}
                               for m in meta_cases]
    out["rot_zyx"] = [g.rot_zyx(*a).tolist() for a in ((0, 0, 0), (40, 3, -2), (-170, 12, 25), (359.9, -7.5, 0.1))]
    out["boresight"] = [g.boresight(*a).tolist() for a in ((0, 0, 0), (0.5, -0.3, 1.0))]
    ad = g.FixedMountAdapter(g.R_BC_PS)
    out["adapter"] = [ad.R_nc(40, 3, -2).tolist(), ad.R_nc(40, 3, -2, g.boresight(0.2, 0.1, -0.4)).tolist(), ad.name]
    p2g = {}
    for name, cam in cams.items():
        R = ad.R_nc(40.0, 3.0, -2.0)
        ne = g.pixel_to_ground(uv, cam, R, 600.0)
        back, valid = g.ground_to_pixel(np.nan_to_num(ne), cam, R, 600.0)
        p2g[name] = [ne.tolist(), back.tolist(), valid.tolist()]
    out["ground"] = p2g
    out["ground_edge"] = [g.pixel_to_ground(np.array([[0.0, 0.0]]), cams["pinhole"], ad.R_nc(0, 80, 0), 300.0).tolist()]
    w = rc.Window(1.5, 90, 70, 40.5, 33.25)
    px = np.array([[0.0, 0.0], [40.5, 33.25], [89.0, 69.0]])
    ne = w.px_to_ne(px)
    out["window"] = dict(px_to_ne=ne.tolist(), ne_to_px=w.ne_to_px(ne).tolist(), origin=w.origin_px.tolist(),
                         grid=[_s(x) for x in w.grid_ne()], centered=rc.Window.centered(2.0, 31, 20).__dict__,
                         bounds=rc.Window.from_bounds(1.5, -100.0, 120.0, -80.0, 90.0).__dict__,
                         bounds_too_big=G.attempt(rc.Window.from_bounds, 0.01, 0, 100, 0, 100),
                         shifted=w.shifted(12.0, -7.0).__dict__, padded=w.padded(10.0).__dict__)
    fp = {}
    for name, cam in cams.items():
        R = ad.R_nc(40.0, 3.0, -2.0)
        pts = rc.footprint_ne(cam, R, 600.0, 60.0, n=12)
        fp[name] = dict(n=len(pts), pts=_s(pts), win=rc.footprint_window(cam, R, 600.0, 1.5).__dict__,
                        win_margin=rc.footprint_window(cam, R, 600.0, 1.5, margin_m=50.0, include_uav=True).__dict__,
                        win_tilt=G.attempt(lambda: rc.footprint_window(cam, ad.R_nc(0, 88, 0), 600.0, 1.5, 10.0).__dict__))
    out["footprint"] = fp
    rng = np.random.default_rng(91)
    img = (_norm01(G.smooth(rng, 256, 320, 2.0)) * 60000).astype(np.uint16) + 100
    rr = {}
    for name, cam in cams.items():
        R = ad.R_nc(40.0, 3.0, -2.0)
        win = rc.footprint_window(cam, R, 600.0, 3.0)
        q, qm = rc.rectify(img, cam, R, 600.0, win)
        q1, qm1 = rc.rectify(img, cam, R, 600.0, win, grid_step=1)
        rr[name] = dict(win=win.__dict__, q=_s(q), mask=_s(qm.astype(np.uint8)), q_step1=_s(q1), mask_step1=_s(qm1.astype(np.uint8)))
    out["rectify"] = rr
    out["rectify_u8"] = _s(rc.rectify((img // 256).astype(np.uint8), cams["pinhole"], ad.R_nc(10, 0, 0), 600.0,
                                          rc.Window.centered(3.0, 90, 80))[0])
    out["rectify_size_error"] = G.attempt(rc.rectify, img[:100], cams["pinhole"], ad.R_nc(0, 0, 0), 600.0, rc.Window.centered(3.0, 20, 20))
    out["refine"] = _refine_case(M, cams, ad)
    return out


def _refine_case(M, cams, ad):
    rf, g = M.refine, M.geometry
    rng = np.random.default_rng(101)
    cam = cams["pinhole"]
    R_true = ad.R_nc(40.0, 3.0, -2.0) @ g.boresight(0.8, -0.5, 0.3)
    pos, h = np.array([120.0, -80.0]), 600.0
    ne = pos + rng.uniform(-150, 150, (40, 2))
    gz = rng.uniform(-3, 3, 40)
    p = np.column_stack([ne, -gz]) - np.array([pos[0], pos[1], -h])
    uv, ok = cam.project(p @ R_true)
    keep = ok & cam.in_image(uv, 3.0)
    src = uv[keep] + rng.normal(0, 0.3, (int(keep.sum()), 2))
    gne = ne[keep]
    R0 = ad.R_nc(40.0, 3.0, -2.0)
    out = {}
    for name, kw in (("flat", {}), ("dem", dict(ground_z=gz[keep])), ("tight_prior", dict(prior_deg=0.5)), ("price", dict(prior_h_frac=0.02))):
        r = rf.refine_pose(src, gne, cam, R0, pos + np.array([6.0, -4.0]), h, **kw)
        out[name] = dict(ne=r["ne"].tolist(), h=r["h"], d_angles=r["d_angles_deg"].tolist(), rms=r["rms_px"], rms_fixed=r["rms_fixed_px"],
                         ne_fixed=r["ne_fixed"].tolist(), h_fixed=r["h_fixed"], n=r["n"], ok=r["ok"])
    out["too_few"] = rf.refine_pose(src[:5], gne[:5], cam, R0, pos, h) is None
    out["n_points"] = int(keep.sum())
    return out


# ------------------------------------------------------------------------------------------------ geo, map reader, cache, DEM
def _write_tif(path, img, res, crs="EPSG:32643", origin=(300000.0, 2120000.0), nodata=0):
    import rasterio
    from rasterio.transform import from_origin
    count = 1 if img.ndim == 2 else img.shape[0]
    with rasterio.open(path, "w", driver="GTiff", width=img.shape[-1], height=img.shape[-2], count=count, dtype=img.dtype, crs=crs,
                       transform=from_origin(origin[0], origin[1], res, res), nodata=nodata) as d:
        if img.ndim == 2:
            d.write(img, 1)
        else:
            d.write(img)


def _latlon_of(x, y, crs="EPSG:32643"):
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
    return lat, lon


def case_geo(M):
    geo = M.geo
    out = {}
    out["utm_epsg"] = [geo.utm_epsg(la, lo) for la, lo in ((19.1, 73.1), (-33.9, 18.4), (0.0, 0.0), (51.5, -0.1), (45.0, 179.9), (45.0, -179.9))]
    out["geodesic_m"] = [float(geo.geodesic_m(*a)) for a in ((19.1, 73.1, 19.2, 73.1), (19.1, 73.1, 19.1, 73.2), (0.0, 0.0, 0.0, 0.0))]
    fr = geo.LocalFrame(19.1, 73.1, "EPSG:32643")
    ne = np.array([[0.0, 0.0], [100.0, -250.0], [-1500.0, 2200.0]])
    la, lo = fr.ne_to_latlon(ne)
    out["frame"] = dict(J=fr.J.tolist(), xy0=fr.xy0.tolist(), conv=fr.convergence_deg, ne_to_xy=fr.ne_to_xy(ne).tolist(),
                        xy_to_ne=fr.xy_to_ne(fr.ne_to_xy(ne)).tolist(), lat=la.tolist(), lon=lo.tolist(),
                        latlon_to_ne=fr.latlon_to_ne(la, lo).tolist(), default_crs=str(geo.LocalFrame(19.1, 73.1).crs))
    rng = np.random.default_rng(111)
    tmp = _tmp()
    img = (_norm01(G.smooth(rng, 420, 520, 3.0)) * 200 + 20).astype(np.uint8)
    img[:10] = 0
    p = tmp / "m.tif"
    _write_tif(p, img, 1.0)
    mp = geo.open_map([str(p)])
    lat, lon = _latlon_of(300260.0, 2119790.0)
    fr = geo.LocalFrame(lat, lon, mp.crs)
    wins = {}
    for name, w in (("2m", M.rectify.Window.centered(2.0, 60, 50)), ("1m", M.rectify.Window.centered(1.0, 80, 70)),
                    ("half", M.rectify.Window.centered(0.5, 64, 64)), ("edge", M.rectify.Window(1.0, 60, 60, 0.0, 0.0)),
                    ("off", M.rectify.Window(1.0, 40, 40, 5000.0, 5000.0)), ("coarse", M.rectify.Window.centered(6.0, 50, 40))):
        img_w, v = mp.sample_window(fr, w)
        wins[name] = [_s(img_w), _s(v.astype(np.uint8))]
    out["sample_window"] = wins
    out["level_usage"] = [mp.level_usage(reset=True), mp.level_usage()]
    rgb = np.stack([img, (img // 2).astype(np.uint8), (255 - img)]).astype(np.uint8)
    p3 = tmp / "rgb.tif"
    _write_tif(p3, rgb, 1.0)
    mp3 = geo.open_map([str(p3)])
    img_w, v = mp3.sample_window(fr, M.rectify.Window.centered(2.0, 40, 40))
    out["rgb_window"] = [_s(img_w), _s(v.astype(np.uint8))]
    # two files as one map: the first wins where they overlap
    p2 = tmp / "m2.tif"
    _write_tif(p2, (img // 3).astype(np.uint8), 1.0, origin=(300000.0 + 300.0, 2120000.0))
    mm = geo.open_map([str(p), str(p2)])
    img_w, v = mm.sample_window(fr, M.rectify.Window.centered(2.0, 120, 60))
    out["mosaic"] = [_s(img_w), _s(v.astype(np.uint8)), mm.res]
    return out


def case_map_cache(M):
    tmp = _tmp()
    rng = np.random.default_rng(121)
    img = (_norm01(G.smooth(rng, 203, 301, 4.0)) * 3900 + 100).astype(np.uint16)
    img[:13] = 0
    img[:, -7:] = 0
    p = tmp / "maps" / "m.tif"
    p.parent.mkdir()
    _write_tif(p, img, 0.5)
    man, outs, hc = M.cache_build(p, tmp)
    out = {"constants": [hc.CACHE_VERSION, list(hc.LEVELS), hc.CACHE_DIR]}
    import rasterio
    lv = {}
    for k, path in outs.items():
        with rasterio.open(path) as ds:
            a = ds.read(1)
            lv[str(k)] = dict(arr=_s(a), dtype=str(a.dtype), res=[ds.res[0], ds.res[1]], size=[ds.width, ds.height], nodata=ds.nodata)
    out["levels"] = lv
    out["manifest"] = dict(version=man["cache_version"], levels={k: {kk: v for kk, v in e.items() if kk not in ("sha256", "file", "bytes")}
                                                               for k, e in man["levels"].items()},
                           source={k: v for k, v in man["source"].items() if k not in ("sha256", "bytes", "path", "file", "name")})
    out["block_mean"] = [_s(hc._block_mean(img[None, :50, :50], k, 0)) for k in (2, 3, 4, 8)] + [_s(hc._block_mean(img[None].astype(np.float32), 4, None)),
                         _s(hc._block_mean(np.stack([img[:60, :60], img[60:120, :60]]), 3, 0))]
    out["sha_len"] = len(hc.sha256(p))
    return out


def _dem_tile(path, lat0, lon0, n=60, step=0.0004, base=130.0, slope=(0.0004, 0.0002)):
    """A small EPSG:4326 elevation tile around (lat0, lon0): a gentle slope plus a seeded bump."""
    import rasterio
    from rasterio.transform import from_origin
    rng = np.random.default_rng(131)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    z = base + (n / 2 - yy) * step * 111000 * slope[0] + (xx - n / 2) * step * 111000 * slope[1] + G.smooth(rng, n, n, 3.0) * 6
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32", crs="EPSG:4326", nodata=-9999.0,
                       transform=from_origin(lon0 - n / 2 * step, lat0 + n / 2 * step, step, step)) as d:
        d.write(z.astype(np.float32), 1)
    return z


def case_dem(M):
    tmp = _tmp()
    lat0, lon0 = 19.1, 73.1
    z = _dem_tile(tmp / "t.tif", lat0, lon0)
    dem = M.dem.DEM.from_folder(tmp)
    rng = np.random.default_rng(132)
    la = lat0 + rng.uniform(-0.011, 0.011, 30)
    lo = lon0 + rng.uniform(-0.011, 0.011, 30)
    out = dict(n_tiles=len(dem.tiles), heights=dem.height(la, lo).tolist(), outside=dem.height([lat0 + 1.0, lat0], [lon0, lon0 + 1.0]).tolist(),
               scalar=dem.height(lat0, lon0).tolist(), tile=_s(z))
    g = M.dem_gate
    alts = np.array([0.0, 100.0, 300.0, 399.0, 400.0, 500.0, 600.0, 799.0, 800.0, 1000.0, 1500.0, 2400.0])
    dzs = np.array([0.0, 5.0, -11.9, 12.0, -18.0, 24.0, 30.0, -60.0])
    out["gate"] = {}
    for name, gate in (("dsm", g.DemGate()), ("dtm", g.DemGate(dem_type="dtm")), ("e_abs", g.DemGate(e_abs=2.0)), ("same", g.DemGate(same_dem_takeoff=True)),
                       ("tol", g.DemGate(tol=0.03)), ("unknown_type", g.DemGate(dem_type="x"))):
        out["gate"][name] = dict(e=gate.e, h_safe=gate.h_safe, grid=[gate.weight(a, dzs).tolist() for a in alts],
                                 scalar=float(gate.weight(700.0, 15.0)),
                                 ortho=[gate.terrain_ortho(a, w, r) for a, w, r in ((600.0, 1.0, 30.0), (600.0, 0.5, 30.0), (600.0, 1.0, 5.0),
                                                                                    (600.0, 1.0, None), (600.0, 1.0, float("nan")), (3000.0, 1.0, 40.0))],
                                 explain=gate.explain(600.0, -20.0, 30.0))
    out["from_calib"] = [(lambda x: None if x is None else [x.dem_type, x.e_abs, x.same_dem_takeoff, x.tol])(g.DemGate.from_calib(c))
                         for c in (None, False, True, {}, dict(dem_type="dtm", tol=0.02, junk=1, log=[1]))]
    ramps = {}
    for name, kw in (("none", {}), ("off", dict(h_off=400.0)), ("both", dict(h_off=400.0, h_full=800.0)), ("full_only", dict(h_full=500.0)),
                     ("narrow", dict(h_off=500.0, h_full=500.0)), ("dtm_ramp", dict(dem_type="dtm", h_off=100.0, h_full=300.0)),
                     ("production", dict(dem_type="dsm", e_abs=None, tol=0.015, h_off=400.0, h_full=800.0))):
        gate = g.RampDemGate(**kw)
        ramps[name] = dict(h_safe=gate.h_safe, e=gate.e, grid=[gate.weight(a, dzs).tolist() for a in alts], arr=gate.weight(alts, 0.0).tolist(),
                           scalar=float(gate.weight(650.0, 3.0)))
    out["ramp"] = ramps
    out["is_subclass"] = issubclass(g.RampDemGate, g.DemGate)
    return out


# ------------------------------------------------------------------------------------------------ synthetic scenes for the Locator
SCENE = dict(size=2000, tex_seed=3, alt=600.0, fx=400.0, att=(40.0, 3.0, -2.0), x0=300000.0, y0=2120000.0, crs="EPSG:32643")
_SCENES = {}


def _scene(M, name, true_ne=(150.0, -200.0), render_seed=0, alt=None, takeoff=None, dem=False, tex_seed=None, size=None):
    """A synthetic map (GeoTIFF, 1 m), one frame rendered from it with a known position, its metadata row. Cached per name."""
    key = (id(M.synth), name)
    if key in _SCENES:
        return _SCENES[key]
    s = dict(SCENE)
    if size:
        s["size"] = size
    if tex_seed is not None:
        s["tex_seed"] = tex_seed
    sy = M.synth
    tmp = _tmp() / name
    tmp.mkdir()
    tex = sy.make_texture(s["size"], seed=s["tex_seed"])
    path = tmp / "map.tif"
    _write_tif(path, tex, 1.0, s["crs"], (s["x0"], s["y0"]), nodata=0)
    half = s["size"] / 2.0
    lat, lon = _latlon_of(s["x0"] + half, s["y0"] - half, s["crs"])
    cam = M.camera.Camera(320, 256, s["fx"], s["fx"], 159.5, 127.5, (0.0, 0.0, 0.0, 0.0, 0.0), "pinhole")
    alt_meta = alt or s["alt"]
    h_true = alt_meta
    meta = dict(lat_sc=lat, lon_sc=lon, alt=alt_meta, yaw=s["att"][0], pitch=s["att"][1], roll=s["att"][2], cam_fx=s["fx"], cam_fy=s["fx"],
                cam_cx=159.5, cam_cy=127.5, cam_k1=0.0, cam_k2=0.0, cam_k3=0.0, cam_p1=0.0, cam_p2=0.0)
    dem_dir = None
    if dem:
        dem_dir = tmp / "dem"
        dem_dir.mkdir()
        _dem_tile(dem_dir / "t.tif", lat, lon, n=80, step=0.0005, base=130.0, slope=(0.003, 0.0015))
        meta["alt_takeoff_pt_dem"] = takeoff if takeoff is not None else 100.0
        # the height the gate gives at the truth: alt - w * (ground - takeoff); the frame is rendered from there
        from pipelines.high_alt.ppt.maps.dem import DEM
        z = float(DEM.from_folder(dem_dir).height(*_latlon_of(s["x0"] + half + true_ne[1], s["y0"] - half + true_ne[0], s["crs"]))[0])
        h_true = alt_meta - (z - meta["alt_takeoff_pt_dem"])
    R = M.geometry.FixedMountAdapter(M.locate.R_BC_PS).R_nc(*s["att"])
    img, _ = sy.render_view(sy.TextureMap(tex, 1.0), cam, R, h_true, np.array(true_ne, float), rng=np.random.default_rng(render_seed))
    _SCENES[key] = dict(path=str(path), tex=tex, img=img, meta=meta, dem_dir=str(dem_dir) if dem_dir else None, lat0=lat, lon0=lon, true_ne=true_ne,
                        h_true=h_true, tmp=tmp)
    return _SCENES[key]


def make_locator(M, sc, cls=None, **kw):
    """The Locator as Localizer.load builds it (constants.json's run_tile_sh + run_frame_defaults), on the synthetic map. Smaller area (500 m)."""
    cls = cls or M.locate.Locator
    args = dict(area_radius_m=500.0, topk=4, area_pool=2, edge_ksize=3, reject_rule="tile", height_temps_c=(10.0, 20.0, 30.0, 40.0, 50.0),
                fine_stage=None, map_cache=False, fallback_min_score=0.1, fallback_gate=2 / 9)
    args.update(kw)
    loc = cls([sc["path"]], **args)
    loc.coarse_kw["max_px"] = 1200
    return loc


def metres(sc, lat, lon):
    """Position as (north, east) metres from the search centre: the golden holds metres, not degrees, so a float tolerance means centimetres."""
    if lat is None or lon is None or not (math.isfinite(lat) and math.isfinite(lon)):
        return None
    c = math.cos(math.radians(sc["lat0"]))
    return [(lat - sc["lat0"]) * 111320.0, (lon - sc["lon0"]) * 111320.0 * c]


SKIP_KEYS = ("ms", "trace", "t_map", "t_feat", "t_coarse", "t_fine", "t_height", "t_tile", "t_fallback", "map_levels")


def summarise(sc, out):
    """The deterministic part of a Locator.locate answer: no timings, positions as metres from the search centre."""
    o = {}
    for k, v in out.items():
        if k in SKIP_KEYS:
            continue
        if k in ("lat", "lon", "lat_answer", "lon_answer"):
            continue
        if k in ("bands_h", "tile_votes", "height_scores", "fallback", "cands"):
            v = json.loads(v) if isinstance(v, str) else v
        if k == "cands":
            v = [[*metres(sc, c[0], c[1]), *c[2:]] for c in v]
        if k == "fallback":
            for t in v:
                t.pop("t_quick", None)
                if "est" in t:
                    t["est"] = [float(x) for x in t["est"]]
        o[k] = G.jsonable(v)
    o["pos"] = metres(sc, out.get("lat"), out.get("lon"))
    o["pos_answer"] = metres(sc, out.get("lat_answer"), out.get("lon_answer"))
    return o


@contextlib.contextmanager
def _record_windows(M):
    """Every precise-search window (m) the pipeline asks for, and every tile window: lets the sigma-sized windows be pinned."""
    seen = []
    mods = [(M.area, "localize_dense"), (M.locate, "localize_dense"), (M.tiles, "localize_dense"), (M.tiles, "reference_window")]
    olds = [getattr(m, n) for m, n in mods]
    real_ld, real_rw = M.pipeline.localize_dense, M.pipeline.reference_window

    def ld(label):
        def f(*a, **k):
            seen.append([label, round(float(k.get("search_m")), 6), len(k.get("rotations", ())), bool(k.get("refine", False))])
            return real_ld(*a, **k)
        return f

    def rw(frame, est_ne, gsd, search_m, *a, **k):
        seen.append(["tile_window", round(float(search_m), 6)])
        return real_rw(frame, est_ne, gsd, search_m, *a, **k)
    labels = ["area", "locate", "tiles"]
    try:
        setattr(M.area, "localize_dense", ld("area"))
        setattr(M.locate, "localize_dense", ld("locate"))
        setattr(M.tiles, "localize_dense", ld("tiles"))
        setattr(M.tiles, "reference_window", rw)
        yield seen
    finally:
        for (m, n), o in zip(mods, olds):
            setattr(m, n, o)


def _run_locate(M, sc, flags="all,cand_fallback,fallback_quick_vote", cls=None, **kw):
    with _flags(M, flags), _record_windows(M) as seen:
        loc = make_locator(M, sc, cls, **kw)
        try:
            out = loc.locate(sc["img"], dict(sc["meta"]))
        finally:
            M.pipeline.FLAT_CACHE.reset()
            M.dense.reset_edge()
    res = summarise(sc, out)
    res["windows"] = seen
    res["sigma_h"] = float(M.scoring.ps_sigma(sc["h_true"], sc["meta"]["cam_fx"]))
    return res


def case_locate_plain(M):
    """The whole Locator on a synthetic 2 km scene, no DEM, the validated flags: coarse search (CPU path) -> precise check -> +-8 sigma re-check
    -> refinement -> height sweep -> tile vote -> answer."""
    sc = _scene(M, "plain")
    return {"scene": dict(true_ne=list(sc["true_ne"]), h=sc["h_true"]), "run": _run_locate(M, sc)}


def case_locate_noflags(M):
    """The same scene without any FAST flag: the original code path (no frame cache, no hill-climb sweep, no re-anchor)."""
    sc = _scene(M, "plain")
    return {"run": _run_locate(M, sc, flags="none", height_temps_c=(20.0, 40.0))}


def case_locate_refused(M):
    """A refusal forced by a tile bar above 1 on rank 1: the coarse ranks 2..4 are tried (fallback log), each with its quick vote."""
    sc = _scene(M, "plain")
    return {"run": _run_locate(M, sc, reject_thr=1.01, fallback_thr=4 / 9)}


def case_locate_dem(M):
    """With a DEM tile and the DEM gate on: the height follows the terrain (RampDemGate ramp 400 -> 800 m), terrain in the tilt refinement."""
    sc = _scene(M, "dem", true_ne=(-120.0, 90.0), render_seed=5, dem=True, tex_seed=4)
    return {"scene": dict(true_ne=list(sc["true_ne"]), h=sc["h_true"]),
            "gate": _run_locate(M, sc, dem_dir=sc["dem_dir"], dem_gate=True)}


def case_locate_no_match(M):
    """A frame with nothing of the map in it (white noise): refused by the tile vote, 3 of 7 tiles agree, just under the 4/9 bar (no fallback)."""
    sc = _scene(M, "plain")
    rng = np.random.default_rng(7)
    noise = (rng.normal(0, 1, (256, 320)) * 3000 + 30000).clip(1, 65535).astype(np.uint16)
    return {"run": _run_locate(M, dict(sc, img=noise), flags="all")}


def case_tiles(M):
    """The tile vote on its own: 3 x 3 tiles of 50% of the frame, each searched +-4 sigma, agreeing if within 2 sigma of the answer; and the
    consensus from the vote, at the true answer, at a wrong one, with and without the re-anchor."""
    sc = _scene(M, "plain")
    sy = M.synth
    s = SCENE
    cam = M.camera.Camera(320, 256, s["fx"], s["fx"], 159.5, 127.5, (0.0, 0.0, 0.0, 0.0, 0.0), "pinhole")
    ad = M.geometry.FixedMountAdapter(M.locate.R_BC_PS)
    tmap = sy.TextureMap(sc["tex"], 1.0)
    sampler = lambda w: tmap.sample(w)       # noqa: E731
    fr = M.pipeline.Frame(sc["img"], cam, s["att"], sc["h_true"], ad)
    out = {"sigma": float(M.scoring.ps_sigma(sc["h_true"], s["fx"]))}
    gsd = sc["h_true"] / s["fx"]
    true = np.array(sc["true_ne"], float)
    with _flags(M, "none"):
        M.pipeline.FLAT_CACHE.reset()
        for name, est in (("true", true), ("off5", true + [5.0, -4.0]), ("off40", true + [40.0, 30.0])):
            v = M.tiles.tile_votes(fr, sampler, est, 0.0, gsd)
            out["votes_" + name] = _s(np.array(v)) if v else []
            out["votes_n_" + name] = len(v)
        out["votes_true_full"] = [[round(x, 3) for x in row] for row in M.tiles.tile_votes(fr, sampler, true, 0.0, gsd)]
        out["votes_window"] = [M.tiles.tile_votes(fr, sampler, true, 0.0, gsd, search_m=m, grid=gr, frac=fc) and 1 for m, gr, fc in
                               ((20.0, 3, 0.5), (60.0, 2, 0.6))]
        frame_fn = lambda ne: fr      # noqa: E731
        for name, ne, kw in (("true", true, {}), ("anchor", true, dict(anchor=(true, 0.0))), ("wrong", true + [90.0, 60.0], {}),
                             ("tol1", true, dict(tol_sigma=1.0, anchor=(true, 0.0))), ("min_h", true, dict(min_height_m=1e6))):
            r = M.tiles.answer_consensus(frame_fn, sampler, ne, None, M.area.FINE_ROTATIONS, **kw)
            out["consensus_" + name] = dict(cons=r["tile_cons"], n=r["tile_n"], votes=r["tile_votes"])
        r = M.tiles.coarse_consensus(frame_fn, sampler, true, 0.0)
        out["coarse_consensus"] = dict(cons=r["tile_cons"], n=r["tile_n"], votes=r["tile_votes"])
        M.pipeline.FLAT_CACHE.reset()
    return out


def case_flat_cache(M):
    """The per-photo frame cache: a hit returns the same pictures as a miss, a different frame or settings miss, reset clears it."""
    sc = _scene(M, "plain")
    s = SCENE
    cam = M.camera.Camera(320, 256, s["fx"], s["fx"], 159.5, 127.5, (0.0, 0.0, 0.0, 0.0, 0.0), "pinhole")
    ad = M.geometry.FixedMountAdapter(M.locate.R_BC_PS)
    fr = M.pipeline.Frame(sc["img"], cam, s["att"], sc["h_true"], ad)
    c = M.pipeline.FlatCache()
    gsd = sc["h_true"] / s["fx"]
    q1, m1, w1, hit1 = c.flat(fr, gsd, 60.0)
    q2, m2, w2, hit2 = c.flat(fr, gsd, 60.0)
    other = M.pipeline.Frame(sc["img"].copy(), cam, s["att"], sc["h_true"], ad)
    _, _, _, hit3 = c.flat(other, gsd, 60.0)
    _, _, _, hit4 = c.flat(other, gsd * 1.01, 60.0)
    st = c.stats()
    c.reset()
    return dict(hits=[hit1, hit2, hit3, hit4], same=bool(np.array_equal(q1, q2) and np.array_equal(m1, m2)), q=_s(q1), mask=_s(m1.astype(np.uint8)),
                win=w1.__dict__, stats=st, after_reset=c.stats(), key_cleared=c.key is None)


# ------------------------------------------------------------------------------------------------ decision logic with scripted inputs
# The matching is replaced by a script so that every boundary of a decision can be hit exactly (a real run never lands on 2/9 or on the bar).
def _frame(M, h=600.0, fx=400.0):
    cam = M.camera.Camera(320, 256, fx, fx, 159.5, 127.5, (0.0, 0.0, 0.0, 0.0, 0.0), "pinhole")
    return M.pipeline.Frame(np.full((256, 320), 20000, np.uint16), cam, SCENE["att"], h, M.geometry.FixedMountAdapter(M.locate.R_BC_PS))


@contextlib.contextmanager
def _patched(*triples):
    olds = [(m, n, getattr(m, n)) for m, n, _ in triples]
    for m, n, v in triples:
        setattr(m, n, v)
    try:
        yield
    finally:
        for m, n, v in olds:
            setattr(m, n, v)


def _tiny_locator(M, **kw):
    tmp = _tmp()
    _write_tif(tmp / "m.tif", np.full((40, 40), 7, np.uint8), 1.0)
    args = dict(area_radius_m=500.0, topk=4, reject_rule="tile", height_temps_c=(10.0, 20.0, 30.0, 40.0, 50.0), fallback_min_score=0.1,
                fallback_gate=2 / 9)
    args.update(kw)
    loc = M.locate.Locator([str(tmp / "m.tif")], **args)
    M.dense.reset_edge()
    return loc


def case_scripted_recheck(M):
    """The +-8 sigma re-check around the winner: where its best spot lands (in sigma), how well it scores and its crop spread decide whether the
    answer moves. near = max(2 sigma, the crop limit 3 sigma)."""
    fr = _frame(M)
    sigma = float(M.scoring.ps_sigma(600.0, 400.0))
    lim = 3.0 * sigma
    out = {"sigma": sigma, "rows": []}
    for dist_s in (1.5, 2.0, 2.9, 2.999, 3.0, 3.001, 3.9, 4.1, 6.0):
        for score in (0.2, 0.4, 0.0999, float("nan")):
            for crop in (0.5 * lim, lim, 1.001 * lim):
                def ld(*a, **k):
                    return dict(success=bool(np.isfinite(score)), est_n=dist_s * sigma, est_e=0.0, dense_score=score, dense_rot=2.0,
                                **({"_crop_args": 1}))

                def cs(d):
                    d.pop("_crop_args", None)
                    d["crop_max_m"] = crop
                    return d
                info = {}
                b = dict(fine_score=0.3, est=(0.0, 0.0), ne=(0.0, 0.0), band_h=600.0)
                with _patched((M.area, "localize_dense", ld), (M.area, "crop_from_state", cs)):
                    r = M.area._recheck(b, 250.0, lambda ne: fr, None, info, 60.0, M.area.FINE_ROTATIONS, (1.0,), "c2f", lim, 0.10,
                                        M.area.RECHECK_MARGIN, 8.0)
                out["rows"].append([dist_s, score, crop, info["recheck_action"], bool(info["recheck_would_move"]), r.get("source", "winner"),
                                    info["recheck_m"], info["recheck_near_m"]])
    return out


def case_scripted_fallback(M):
    """One fallback candidate (coarse rank 2..4): the quick vote must reach the gate (2/9) to earn the sweep, the real vote the 4/9 bar (or the
    fallback bar), the precise score the 0.10 bar; a candidate landing within 2 sigma of an answer already refused is not voted twice."""
    fr = _frame(M)
    sigma = float(M.scoring.ps_sigma(600.0, 400.0))
    rows = []
    for quick in (0.0, 2 / 9 - 2e-9, 2 / 9 - 5e-10, 2 / 9, 3 / 9):
        for real in (3 / 9, 4 / 9 - 2e-9, 4 / 9 - 5e-10, 4 / 9, 0.9):
            for score in (0.0999, 0.1, 0.5):
                for thr in (None, 0.6):
                    rows.append((quick, real, score, thr, 100.0))
    for off in (2 * sigma - 0.01, 2 * sigma, 2 * sigma + 0.01):
        rows.append((1.0, 1.0, 0.5, None, off))
    out = []
    with _flags(M, "all,cand_fallback,fallback_quick_vote"):
        for quick, real, score, thr, off in rows:
            loc = _tiny_locator(M, fallback_thr=thr)
            votes = [quick, real]
            seen = []

            def area_fine(cands, info, *a, **k):
                info["winner_final"] = dict(est=(1.0, 1.0), fine_rot=2.0)
                return dict(success=True, est_n=off, est_e=0.0, dense_score=score)

            def consensus(*a, **k):
                seen.append(k.get("anchor") is not None)
                return dict(tile_cons=votes[min(len(seen) - 1, 1)], tile_n=9, tile_votes=[])

            loc._height_sweep = lambda img, m, fr_, sampler, res, frame_fn, fine_m, turn=None: (
                res, frame_fn, dict(height_T=20.0, height_f=1.0, height_scores="[]", t_height=0.0, _anchor=None))
            tried = [(0.0, 0.0, 0.0)]
            with _patched((M.area, "area_fine", area_fine), (M.tiles, "answer_consensus", consensus)):
                log, got = loc._try_fallback("img", {}, None, None, dict(score=0.2, ne=(0.0, 0.0)), 1, fr, 5.0, lambda ne: fr, None, tried)
            log.pop("t_quick", None)
            log.pop("t_tile", None)
            out.append([quick, real, score, thr, off, log, got is not None and [bool(got[4]["refused"]), got[3]["tile_cons"]], len(seen), len(tried)])
    return {"rows": out}


def case_scripted_sweep(M):
    """The height sweep on the winner: which temperature's precise score wins (the first maximum), failures, the hill-climb order, narrowing."""
    sc = _scene(M, "plain")
    fr = M.geo.LocalFrame(sc["lat0"], sc["lon0"], "EPSG:32643")
    out = {}
    scripts = {"peak_mid": [.3, .5, .4, .2, .1], "tie": [.3, .5, .5, .4, .2], "all_equal": [.5] * 5, "failures": [None, .2, None, .2, .1],
               "all_fail": [None] * 5, "rising": [.1, .2, .3, .4, .5], "falling": [.5, .4, .3, .2, .1], "hill_stop": [.2, .5, .3, .9, .95]}
    for flags in ("none", "sweep_hill", "sweep_narrow"):
        for name, sco in scripts.items():
            loc = _tiny_locator(M)
            calls = []

            def ld(F, sampler, ane, gsd, **k):
                t = int(round(F.h / 600.0 * 288.15 - 273.15))
                s_ = sco[(10, 20, 30, 40, 50).index(t)]
                calls.append([t, len(k["rotations"]), round(float(k["search_m"]), 6)])
                if s_ is None:
                    return dict(success=False)
                return dict(success=True, dense_score=s_, est_n=float(t), est_e=1.0, est0_n=float(t), est0_e=2.0, dense_rot=4.0)
            res0 = dict(est_n=0.0, est_e=0.0, dense_score=0.1, success=True)
            with _flags(M, flags), _patched((M.locate, "localize_dense", ld)):
                res, ffn, hs = loc._height_sweep(sc["img"], dict(sc["meta"]), fr, None, res0, lambda ne: _frame(M), None, turn=4.0)
            hs.pop("t_height", None)
            anchor = hs.pop("_anchor")
            out[f"{flags}|{name}"] = dict(res=res, hs=hs, calls=calls, anchor=None if anchor is None else [anchor[0].tolist(), anchor[1]],
                                          h=float(ffn(np.array([0.0, 0.0])).h))
    return out


def case_scripted_refine(M):
    """Accepting the tilt refinement: it must explain the matched spots clearly better than the readings (rms < 0.7 x the fixed rms), the tilt
    change at most 4 deg, a converged fit, and at least 15 matched blocks."""
    fr = _frame(M)
    out = []
    for n_pts in (14, 15, 20):
        for dev in (3.9, 4.0, 4.1):
            for ratio in (0.5, 0.69, 0.7, 0.71, 0.8):
                for ok in (True, False):
                    def rp(*a, **k):
                        return dict(ne=np.array([5.0, 6.0]), h=611.0, d_angles_deg=np.array([dev, 0.0, 0.0]), rms_px=ratio, rms_fixed_px=1.0, ok=ok)
                    res = dict(est_n=1.0, est_e=2.0, corr_src_px=np.zeros((n_pts, 2)), corr_ground_ne=np.zeros((n_pts, 2)))
                    with _patched((M.refine, "refine_pose", rp)):
                        M.pipeline._refine_answer(res, fr, None, 3.0, 4.0)
                    out.append([n_pts, dev, ratio, ok, {k: v for k, v in res.items() if not k.startswith("corr")}])
    res = dict(est_n=1.0, est_e=2.0, corr_src_px=np.zeros((20, 2)), corr_ground_ne=np.zeros((20, 2)))
    with _patched((M.refine, "refine_pose", lambda *a, **k: None)):
        M.pipeline._refine_answer(res, fr, None, 3.0, 4.0)
    out.append(["none", {k: v for k, v in res.items() if not k.startswith("corr")}])
    return {"rows": out}


def case_scripted_area_fine(M):
    """The fine stage for coarse rank 1 with the matching scripted: precise check (2 sigma window), re-check (8 sigma), then the tilt refinement,
    whose answer is taken only when it moved the position by at most 2 sigma; a precise check that fails keeps the coarse peak; a candidate below
    the ground is dropped."""
    sigma = float(M.scoring.ps_sigma(600.0, 400.0))
    out = []
    loc = _tiny_locator(M)
    for case, shift_s in (("shift", 1.5), ("shift", 1.99), ("shift", 2.0), ("shift", 2.01), ("shift", 3.0), ("precise_fails", 0.5),
                          ("refine_fails", 0.5), ("below_ground", 0.5)):
        fr = _frame(M, h=10.0 if case == "below_ground" else 600.0)
        calls = []

        def ld(F, sampler, ne, gsd, **k):
            calls.append([round(float(k["search_m"]), 6), bool(k.get("refine", False)), bool(k.get("crop_test", False))])
            n = len(calls)
            if n == 1:
                if case == "precise_fails":
                    return dict(success=False)
                return dict(success=True, est_n=3.0, est_e=4.0, dense_score=0.3, dense_rot=2.0, dense_scale=1.0, crop_max_m=7.0)
            if n == 2:                                   # the re-check: finds nothing different
                return dict(success=False)
            if case == "refine_fails":
                return dict(success=False)
            return dict(success=True, est_n=3.0 + shift_s * sigma, est_e=4.0, dense_score=0.31, crop_max_m=11.0, refined=True, n_blocks=20)
        cands = [dict(ne=(0.0, 0.0), score=0.5, rot=0.0), dict(ne=(50.0, 50.0), score=0.4, rot=0.0)]
        info = {"_F0": fr, "coarse_gsd": 5.0}
        with _flags(M, "none"), _patched((M.area, "localize_dense", ld), (M.area, "crop_from_state", lambda d: d)):
            res = M.area.area_fine(cands, info, lambda ne: fr, None, ground_z_fn=None, **loc.fine_kw)
        r = {k: res.get(k) for k in ("success", "est_n", "est_e", "dense_score", "crop_max_m", "decided_by", "stage", "refined", "fine_search_m",
                                     "crop_limit_m")}
        r["refine"] = {k: v for k, v in info.get("refine", {}).items() if k in ("accepted", "shift_m", "success", "crop_measured")}
        r["recheck"] = info.get("recheck_action")
        out.append([case, shift_s, r, calls])
    return {"sigma": sigma, "rows": out}


def case_scripted_height_fn(M):
    """The flying height the coarse search and the checks use: altitude + take-off height - ground, or with the DEM gate altitude - w x (ground -
    take-off) where w follows the altitude ramp 400 -> 800 m (RampDemGate) or the terrain override; at points of a gently sloping synthetic DEM."""
    tmp = _tmp()
    lat0, lon0 = 19.1, 73.1
    (tmp / "dem").mkdir()
    _dem_tile(tmp / "dem" / "t.tif", lat0, lon0, n=80, step=0.0005, base=130.0, slope=(0.003, 0.0015))
    fr = M.geo.LocalFrame(lat0, lon0, "EPSG:32643")
    ne = np.array([[0.0, 0.0], [300.0, -200.0], [-450.0, 380.0], [900.0, 900.0], [5e5, 5e5]])
    out = {}
    for gate in (True, False):
        loc = _tiny_locator(M, dem_dir=str(tmp / "dem"), dem_gate=gate)
        for takeoff in (130.0, 126.0, 100.0, None):
            for alt in (200.0, 399.0, 450.0, 600.0, 799.0, 1000.0, 1900.0):
                m = dict(alt=alt)
                if takeoff is not None:
                    m["alt_takeoff_pt_dem"] = takeoff
                fn = loc.height_fn(m, fr)
                out[f"{gate}|{takeoff}|{alt}"] = fn(ne).tolist()
    out["no_dem"] = _tiny_locator(M).height_fn(dict(alt=600.0), fr)
    return out


# ------------------------------------------------------------------------------------------------ registry
CASES = dict(constants=case_constants, scoring=case_scoring, reject=case_reject, fast=case_fast, area_helpers=case_area_helpers, cfog=case_cfog,
             dense=case_dense, photo=case_photo, geo=case_geo, map_cache=case_map_cache, dem=case_dem, tiles=case_tiles, flat_cache=case_flat_cache,
             locate_plain=case_locate_plain, locate_noflags=case_locate_noflags, locate_refused=case_locate_refused, locate_dem=case_locate_dem,
             locate_no_match=case_locate_no_match, scripted_recheck=case_scripted_recheck, scripted_fallback=case_scripted_fallback,
             scripted_sweep=case_scripted_sweep, scripted_refine=case_scripted_refine, scripted_area_fine=case_scripted_area_fine, scripted_height_fn=case_scripted_height_fn)
# the cases that run the Locator compare with the looser tolerance above
LOOSE = {"locate_plain", "locate_noflags", "locate_refused", "locate_dem", "locate_no_match", "tiles"}


def compute(M):
    return {name: fn(M) for name, fn in CASES.items()}


def write_all(M, outdir, only=(), log=lambda area: None):
    """Run every case and write its golden file (one top-level key per line, as goldenlib.dump does)."""
    Path(outdir).mkdir(parents=True, exist_ok=True)
    for area, fn in CASES.items():
        if only and area not in only:
            continue
        G.dump(Path(outdir) / f"{area}.json", {k: G.jsonable(v) for k, v in fn(M).items()})
        log(area)


def compare(area, actual, expected):
    """Differences between a case's answer and its golden (G.mismatches with the tolerance of that area)."""
    old = G.RTOL, G.ATOL
    if area in LOOSE:
        G.RTOL, G.ATOL = LOCATE_RTOL, LOCATE_ATOL
    if area in CROSS_PLATFORM and platform.machine() not in ("x86_64", "AMD64"):
        G.RTOL, G.ATOL = PLATFORM_RTOL, PLATFORM_ATOL
    try:
        return G.mismatches(G.jsonable(actual), expected)
    finally:
        G.RTOL, G.ATOL = old
