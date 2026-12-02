"""Seeded inputs and the CPU-only functions of the low-altitude code that decide answers, for the golden (characterisation) tests.

Each `case_<area>(M)` takes a namespace `M` holding the modules under test and returns a JSON-able dict. The goldens in tests/golden/ are
that dict produced once from the ORIGINAL code (see tests/golden/README.md); the tests run the same inputs through the code in this
repository and compare. scripts/update_golden.py regenerates them from the current repository code.

Nothing here needs torch, rasterio, weights, a map or a GPU: numpy and OpenCV only. Everything random is seeded, everything written goes
to a temporary directory.

This file is deliberately not a test module (pytest.ini collects golden_test_*.py).
"""
import ast
import io as stdio
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code"
GOLDEN = Path(__file__).resolve().parent / "golden"

# float comparison (JSON stores float64 values of float32 results exactly; this only absorbs library rounding)
RTOL, ATOL = 1e-5, 1e-6


# ------------------------------------------------------------------------------------------------ module namespaces
def repo_mods():
    """The modules of this repository, as the namespace the cases take."""
    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    from common import camera, io, serve_support
    from map_prep import sat_tiles
    from pipelines.low_alt import cfog, locate, multicrop, rule
    from retrieval import whiten
    from uav_prep import uav_query
    return SimpleNamespace(
        camera=camera, io=io, serve_support=serve_support, sat_tiles=sat_tiles, cfog=cfog, locate=locate, multicrop=multicrop,
        rule=rule, whiten=whiten, uav_query=uav_query,
        rule_path=str(CODE / "pipelines" / "low_alt" / "rule" / "frozen_R2na_x3.json"),
        q02_path=str(CODE / "map_prep" / "q02_tiles.py"),
        paths_path=str(CODE / "map_prep" / "paths.py"),
        prep_v2_path=str(CODE / "uav_prep" / "prep_v2.py"))


def extract(path, funcs, consts, glb):
    """Top-level functions `funcs` and literal constants `consts` of a module that cannot be imported on a CPU-only machine (it imports
    rasterio, reads the environment or creates folders at import), compiled on their own into a namespace seeded with `glb`."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    ns = dict(glb)
    found = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in consts:
            ns[node.targets[0].id] = ast.literal_eval(node.value)
            found.add(node.targets[0].id)
        elif isinstance(node, ast.FunctionDef) and node.name in funcs:
            exec(compile(ast.Module([node], []), str(path), "exec"), ns)    # noqa: S102  (our own source file, never data)
            found.add(node.name)
    missing = (set(funcs) | set(consts)) - found
    if missing:
        raise KeyError(f"{path}: not found: {sorted(missing)}")
    return SimpleNamespace(**ns)


# ------------------------------------------------------------------------------------------------ helpers
def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def attempt(fn, *a, **kw):
    """{"ok": value} or {"error": [exception type, message]}: error behaviour is part of what is pinned."""
    try:
        return {"ok": jsonable(fn(*a, **kw))}
    except Exception as exc:                               # noqa: BLE001
        return {"error": [type(exc).__name__, str(exc)]}


def summ(a, step=11):
    """A compact, sensitive fingerprint of an array: shape, sums (overall and per leading index) and every step-th value."""
    a = np.asarray(a)
    flat = a.astype(np.float64).ravel()
    out = dict(shape=list(a.shape), sum=float(flat.sum()), sumsq=float((flat * flat).sum()), sample=flat[::step].tolist())
    if a.ndim == 3:
        out["per_channel"] = a.astype(np.float64).sum(axis=(1, 2)).tolist()
    return out


def smooth(rng, h, w, sigma=1.2):
    return cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), sigma)


def write_dir(base, names):
    for n in names:
        p = Path(base, n)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")


# ------------------------------------------------------------------------------------------------ the answer rule
def case_rule(M):
    rule = M.rule.Rule(M.rule_path)
    out = dict(feats=rule.feats, cut=rule.cut, mu=rule.mu, sd=rule.sd, w=rule.w)
    rng = np.random.default_rng(11)
    rows = []
    for i in range(60):
        x1 = dict(peak=rng.uniform(0.05, 0.95), margin=rng.uniform(0, 0.3), psr=rng.uniform(1, 18), shift_m=rng.uniform(0, 300),
                  level_m=float(rng.choice([160.0, 226.274, 320.0, 452.548])), winner_score=rng.uniform(0, 1), n_crops=int(rng.integers(1, 30)))
        x3 = dict(winner_src=str(rng.choice(["vote", "vote2", "sq", "cfog", "x1"])), winner_src_rank=int(rng.integers(-1, 60)),
                  x3_inliers=int(rng.integers(-2, 220)), x3_inlier_ratio=rng.uniform(0, 1), x3_agree_cfog1=bool(rng.integers(0, 2)),
                  x3_runner_ratio=rng.uniform(0, 1.6))
        texture = rng.uniform(0.0, 0.4)
        sig = M.rule.Rule.signals(x1, x3, texture)
        if i % 9 == 0:
            sig["psr"] = float("nan")                      # NaN becomes 0
        if i % 13 == 0:
            sig["x3_runner_ratio"] = 1e9                   # exercises the +-30 clamp of the logit
        ans, p = rule.answer(sig)
        rows.append(dict(i=i, signals=sig, prob=p, answer=bool(ans)))
    out["rows"] = rows
    # signals spread around the rule's own operating point, so both answers and every part of the logit are exercised
    direct = []
    for i in range(80):
        z = rng.normal(-0.2, 1.3, len(rule.feats))
        sig = {k: float(rule.mu[j] + rule.sd[j] * z[j]) for j, k in enumerate(rule.feats)}
        ans, p = rule.answer(sig)
        direct.append(dict(i=i, prob=p, answer=bool(ans)))
    out["direct"] = direct
    # the cut is inclusive: P == cut answers, anything below does not
    sig = {k: float(rule.mu[j] + rule.sd[j] * 0.1) for j, k in enumerate(rule.feats)}
    p = rule.prob(sig)
    rule.cut = p
    at = rule.answer(sig)[0]
    rule.cut = math.nextafter(p, 2.0)
    above = rule.answer(sig)[0]
    out["cut_boundary"] = dict(p=p, at_cut=bool(at), just_above=bool(above))
    # the logit is clamped to +-30: a probability that small or that close to 1 only shows in its logarithm
    lo = {k: float(rule.mu[j] - 1e6 * rule.sd[j]) for j, k in enumerate(rule.feats)}
    hi = {k: float(rule.mu[j] + 1e6 * rule.sd[j]) for j, k in enumerate(rule.feats)}
    out["extremes"] = dict(log_p_low=math.log(max(rule.prob(lo), 1e-300)), log_p_low_hi_side=math.log(max(rule.prob(hi), 1e-300)),
                           log_one_minus_p_hi=math.log(max(1.0 - rule.prob(hi), 1e-300)), log_one_minus_p_lo=math.log(max(1.0 - rule.prob(lo), 1e-300)))
    return out


# ------------------------------------------------------------------------------------------------ multi-crop and vote
def case_multicrop(M):
    mc = M.multicrop
    out = dict(consts=dict(STEP_FRAC=mc.STEP_FRAC, MIN_VALID=mc.MIN_VALID, VOTE_WEIGHT_C=mc.VOTE_WEIGHT_C))
    out["grid"] = {f"{w}x{h}_{s}_{f}": mc.crop_grid(w, h, s, f) for w, h, s, f in
                   [(320.0, 320.0, 226.274, 0.5), (320.0, 320.0, 160.0, 0.5), (320.0, 320.0, 320.0, 0.5), (500.0, 400.0, 160.0, 0.5),
                    (500.0, 400.0, 160.0, 0.25), (300.0, 300.0, 400.0, 0.5), (640.0, 480.0, 226.274, 0.5)]}
    rng = np.random.default_rng(5)
    votes = {}
    for name, (n_crops, n_hits, T, T2) in dict(small=(4, 6, 320.0, 226.274), wide=(9, 12, 452.548, 320.0), single=(1, 5, 160.0, 113.137)).items():
        offsets = mc.crop_grid(T * 1.19, T * 1.19, T2)[:n_crops]
        n_crops = len(offsets)
        truth = rng.uniform(-2000, 2000, 2)
        lists = []
        for oe, on in offsets:
            hits = []
            for r in range(n_hits):
                if r in (0, 2, 4) and r < n_hits:         # a few hits agree on one place, the rest are scattered
                    e, n = truth[0] + oe + rng.normal(0, T2 / 8), truth[1] + on + rng.normal(0, T2 / 8)
                else:
                    e, n = rng.uniform(-3000, 3000, 2)
                hits.append(dict(centre_e=float(e), centre_n=float(n)))
            lists.append(hits)
        votes[name] = dict(offsets=offsets, T=T, T2=T2, out=mc.vote(lists, offsets, T, T2), top5=mc.vote(lists, offsets, T, T2, k_out=5, nms_frac=0.25))
    # exact ties: two crops, identical rank-0 hits at two places, so only the tie-break decides the order
    tie = [[dict(centre_e=0.0, centre_n=0.0), dict(centre_e=900.0, centre_n=0.0)], [dict(centre_e=900.0, centre_n=0.0), dict(centre_e=0.0, centre_n=0.0)]]
    votes["tie"] = dict(out=mc.vote(tie, [(0.0, 0.0), (0.0, 0.0)], 320.0, 226.274))
    votes["empty"] = dict(out=mc.vote([], [], 320.0, 226.274), no_hits=mc.vote([[]], [(0.0, 0.0)], 320.0, 226.274))
    out["vote"] = votes
    base = smooth(rng, 72, 80, 1.5)
    out["cut"] = dict(
        same=summ(mc.cut(base, 1.0, 0.0, 0.0, 40.0, 40.0, 16, 16)),
        shifted=summ(mc.cut(base, 1.0, 7.5, -4.0, 40.0, 30.0, 20, 15)),
        downsample=summ(mc.cut(base, 0.5, 3.0, 2.0, 64.0, 64.0, 16, 16)),
        clipped=summ(mc.cut(base * 2, 1.0, -9.0, 5.0, 50.0, 50.0, 12, 12, clip=(0.0, 1.0))),
        nearest=summ(mc.cut(base, 1.0, 1.0, 1.0, 30.0, 30.0, 10, 10, interp=cv2.INTER_NEAREST)))
    return out


# ------------------------------------------------------------------------------------------------ CFOG (numpy / OpenCV part)
def case_cfog(M):
    C = M.cfog
    rng = np.random.default_rng(3)
    out = dict(N_ORI=C.N_ORI)
    img = smooth(rng, 28, 36, 1.0)
    feats = {}
    for name, kw in dict(default={}, abs_diff=dict(chan="abs", grad="diff"), no_norm=dict(norm=False), no_osmooth=dict(osmooth=False),
                         sigma08=dict(sigma=0.8)).items():
        feats[name] = summ(C.cfog(img, **kw), step=37)
    out["cfog"] = feats
    window = smooth(rng, 40, 52, 1.0)
    Fw = C.cfog(window)
    crop = window[9:9 + 20, 14:14 + 24]
    Fq = C.cfog(crop)
    mask = np.ones(crop.shape, bool)
    mask[:, :4] = False
    mask[:3, :] = False
    corr = {}
    for name, (m, score) in dict(ncc=(None, "ncc"), ncc_masked=(mask, "ncc"), corr=(None, "corr"), corr_masked=(mask, "corr")).items():
        surf = C.correlate(Fq, Fw, m, score)
        pk, (r, c) = C.psr(surf)
        corr[name] = dict(shape=list(surf.shape), argmax=[int(v) for v in np.unravel_index(np.argmax(surf), surf.shape)], max=float(surf.max()),
                          psr=pk, psr_rc=[r, c], surface=summ(surf, step=5))
    out["correlate"] = corr
    flat = np.zeros((12, 12), np.float32)
    flat[5, 5] = 1.0
    out["psr_small_excl"] = dict(zip(("psr", "rc"), C.psr(flat, excl=2)))
    return out


# ------------------------------------------------------------------------------------------------ camera and geometry
def case_camera(M):
    cam = M.camera
    out = dict(consts=dict(SIGMA_FLOOR_M=cam.SIGMA_FLOOR_M, GSD_FACTOR=cam.GSD_FACTOR, MIN_ALT_M=cam.MIN_ALT_M, EARTH_RADIUS_M=cam.EARTH_RADIUS_M))
    angles = [-720, -540, -361, -360, -180, -179.99, -0.0, 0, 8, 179.99, 180, 180.01, 352, 359.9, 360, 540, 725.5]
    out["wrap180"] = [[a, cam.wrap180(a)] for a in angles]
    metas = []
    for alt in (0.0, 50.0, 100.0, 100.5, 250.0, 499.9, 500.0, 1200.0, 3000.0):
        for fx in (400.0, 812.5):
            metas.append(dict(alt=alt, cam_fx=fx, cam_fy=fx, cam_cx=160.0, cam_cy=128.0, yaw=352.0, pitch=-3.5, roll=200.0,
                              cam_k1=0.1, cam_k2=None, cam_p1=-0.01, cam_p2=0.002))
    rows = []
    for m in metas:
        s = cam.sigma_m(m)
        errs = [s * k for k in (0, 0.5, 1, 1.0001, 2, 2.0001, 4, 4.0001, 8, 8.0001, 50)]
        rows.append(dict(alt=m["alt"], fx=m["cam_fx"], gsd=cam.gsd_m_per_px(m), sigma=s, points=[cam.points_for_error(e, m) for e in errs]))
    out["scoring"] = rows
    out["attitude"] = cam.attitude(metas[0])
    out["intrinsics"] = cam.intrinsics(metas[0])
    out["distortion"] = [cam.distortion(metas[0]), cam.distortion({})]
    pts = [((26.1, 72.2), (26.1, 72.2)), ((26.1, 72.2), (26.12, 72.25)), ((-33.0, 151.0), (-33.01, 151.02)), ((0.0, 179.99), (0.0, -179.99)), ((89.9, 10.0), (89.9, 190.0))]
    out["haversine"] = [cam.haversine_m(a[0], a[1], b[0], b[1]) for a, b in pts]
    out["metres_per_degree"] = [cam.metres_per_degree(lat) for lat in (0.0, 26.1, -45.0, 80.0)]
    out["offset"] = [cam.offset_to_latlon(26.1, 72.2, n, e) for n, e in ((0, 0), (1000, 0), (0, 1000), (-250.5, 4999.0))]
    return out


# ------------------------------------------------------------------------------------------------ protocol input parsing
def case_io(M):
    io = M.io
    cols = "filename,lat_sc,lon_sc,alt,yaw,pitch,roll,cam_fx,cam_fy,cam_cx,cam_cy,alt_takeoff_pt_dem,note"
    header = io.parse_header(cols + "\n")
    out = dict(NUMERIC=io.NUMERIC, REQUIRED=io.REQUIRED, header=header)
    out["bad_headers"] = [attempt(io.parse_header, h) for h in ("name,lat\n", "\n", '"filename",lat_sc\n', "﻿filename,lat_sc\n")]
    rows = [
        "a.png,26.1,72.2,300,10,-2,0,500,500,160,128,12.5,hello\n",
        '"b,c.png",26.1,72.2,499.9,352,0,0,500,500,160,128,,"quoted, comma"\n',
        "d.png,26.1,72.2,500,0,0,0,500,500,160,128,nan,x\n",
        "e.png,26.1,72.2,,0,0,0,500,500,160,128,,\n",
        "f.png,26.1,72.2,300,0,0,0,500,500,160,abc,,\n",
        "g.png,26.1\n",
        "h.png,26.1,72.2,inf,0,0,0,500,500,160,128,,\n",
        ",26.1,72.2,300,0,0,0,500,500,160,128,,\n",
        "   ,1\n",
        "\n",
        '"unterminated,1,2\n',
    ]
    out["rows"] = [dict(name=attempt(io.row_filename, r), meta=attempt(io.parse_row, header, r)) for r in rows]
    out["image_path"] = io.image_path("/x/images", "a.png")
    return out


# ------------------------------------------------------------------------------------------------ whitening
def case_whiten(M):
    wh = M.whiten
    out = dict(consts=dict(N_DIRECTIONS=wh.N_DIRECTIONS, SAMPLE_SIZE=wh.SAMPLE_SIZE, SEED=wh.SEED, MIN_TILES_FOR_WHITEN=wh.MIN_TILES_FOR_WHITEN, EPS=wh.EPS))
    rng = np.random.default_rng(21)
    D, N = 12, wh.MIN_TILES_FOR_WHITEN + 200
    scales = np.linspace(3.0, 0.3, D)
    X = (rng.normal(size=(N, D)) * scales + rng.normal(size=D)).astype(np.float32)
    mu, W = wh.fit_whiten(X, n_directions=6)
    # eigenvector signs are a free choice of the LAPACK build: pin sign-free quantities (mean, column norms, Gram matrix of projections)
    Q = (rng.normal(size=(5, D)) * scales).astype(np.float32)
    Y = wh.apply_whiten(Q, mu, W)
    out["fit"] = dict(mu=mu, W_shape=list(W.shape), W_col_norms=np.linalg.norm(W, axis=0), gram=Y @ Y.T, row_norms=np.linalg.norm(Y, axis=1),
                      dtype=[str(mu.dtype), str(W.dtype), str(Y.dtype)])
    out["fit_full_k"] = list(wh.fit_whiten(X, n_directions=1024)[1].shape)
    out["too_few"] = [v is None for v in wh.fit_whiten(X[:wh.MIN_TILES_FOR_WHITEN - 1])]
    # apply with a fixed transform is deterministic: pin it exactly
    mu0 = np.arange(D, dtype=np.float32) / 10
    W0 = (np.arange(D * 4, dtype=np.float32).reshape(D, 4) % 7 - 3) / 5
    out["apply_fixed"] = wh.apply_whiten(Q.astype(np.float64), mu0, W0)
    out["apply_zero_row"] = wh.apply_whiten(np.tile(mu0, (2, 1)), mu0, W0)
    out["apply_none"] = attempt(wh.apply_whiten, Q, None, None)
    sample = {n: wh._sample_indices(n, np.random.default_rng(0)) for n in (10, wh.SAMPLE_SIZE, wh.SAMPLE_SIZE + 5000)}
    out["sample_indices"] = {str(n): dict(len=len(i), head=i[:8], tail=i[-8:], sum=int(i.sum()), sorted=bool((np.diff(i) > 0).all())) for n, i in sample.items()}
    return out


# ------------------------------------------------------------------------------------------------ serve_support helpers
def case_serve_support(M):
    S = M.serve_support
    rng = np.random.default_rng(8)
    out = dict(PYRAMID_FACTORS=S.PYRAMID_FACTORS, MAP_EXT=S.MAP_EXT)
    v = rng.normal(size=(2500, 6)).astype(np.float32)
    out["unit"] = dict(chunked=summ(S.unit(v, chunk=1024)), small_chunk=summ(S.unit(v, chunk=7)), vec=S.unit(np.array([3.0, 4.0])), zero=S.unit(np.zeros((2, 3))))
    xy = np.cumsum(rng.uniform(0, 200, size=(50, 2)), axis=0)
    on_radius = np.array([[0.0, 0.0], [300.0, 0.0], [0.0, 300.5], [600.5, 0.0], [1000.0, 1000.0]])      # one point exactly `radius` away
    out["nms"] = dict(all=S.nms(xy, 300.0), k4=S.nms(xy, 150.0, k=4), none_removed=S.nms(xy, 0.0), empty=S.nms(np.zeros((0, 2)), 5.0),
                      on_radius=S.nms(on_radius, 300.0))
    x = np.array([[-0.1, 0.0, 0.001, 0.5], [0.5019, 0.999, 1.0, 1.7]], np.float32)
    out["quantize8"] = S.quantize8(x)
    grey = smooth(rng, 32, 40, 2.0)
    mask = np.ones(grey.shape, bool)
    mask[:6, :10] = False
    out["flatfield"] = dict(masked=summ(S.flatfield(grey, mask, 0.125), step=17), empty_mask=summ(S.flatfield(grey, np.zeros_like(mask), 0.125), step=17))
    img = smooth(rng, 40, 48, 2.0)
    nu = {}
    for b in (0.0, 37.5, -90.0, 181.0):
        r, m = S.north_up(img, np.ones(img.shape, bool), b)
        nu[str(b)] = dict(img=summ(r, step=13), mask_sum=int(m.sum()))
    out["north_up"] = nu
    with tempfile.TemporaryDirectory() as d:
        write_dir(d, ["A/s1.tif", "A/s1.tif.aux", "A/pyramid/p_x4.tif", "B/s2.TIFF", "B/BAND_META.txt.keep", "C/z.tiff", "root.tif"])
        Path(d, "A", "BAND_META.txt").write_text("Foo=1\nDateOfPass=3-Mar-2021\n")
        Path(d, "B", "BAND_META.txt").write_text("DateOfPass=17-DEC-2022\n")
        Path(d, "C", "BAND_META.txt").write_text("DateOfPass=garbage\n")
        out["map_files"] = [os.path.relpath(p, d) for p in S.map_files(d)]
        out["date_of_pass"] = [S._date_of_pass(os.path.join(d, p)) for p in ("A/s1.tif", "B/s2.TIFF", "C/z.tiff", "root.tif", "nowhere/x.tif")]
        out["pyramid_path"] = [S.pyramid_path(os.path.join(d, p), f, d, "/pyr") for p, f in (("A/s1.tif", 4), ("B/s2.TIFF", 16), ("root.tif", 2))]
        out["pyramid_path_no_mapdir"] = S.pyramid_path("/m/a-b c/scene.1.tif", 8, None, "/pyr")
        raw = (rng.random((24, 30)) * 60000).astype(np.uint16)
        cv2.imwrite(os.path.join(d, "t.png"), raw)
        out["texture"] = S.texture(os.path.join(d, "t.png"))
    return out


# ------------------------------------------------------------------------------------------------ satellite tiles and map-prep arithmetic
class _Affine:
    def __init__(self, a, b, c, d, e, f):
        self.a, self.b, self.c, self.d, self.e, self.f = a, b, c, d, e, f

    def __mul__(self, xy):
        x, y = xy
        return (self.a * x + self.b * y + self.c, self.d * x + self.e * y + self.f)


class _Crs:
    def __init__(self, geographic):
        self.is_geographic = geographic


class _Src:
    def __init__(self, transform, crs, width, height):
        self.transform, self.crs, self.width, self.height, self.name = transform, crs, width, height, "fake.tif"


def case_tiles(M):
    st = M.sat_tiles
    out = dict(consts=dict(MIN_FOOTPRINT_M=st.MIN_FOOTPRINT_M, MAX_FOOTPRINT_M=st.MAX_FOOTPRINT_M, LEVEL_RATIO=st.LEVEL_RATIO,
                           STRIDE_FRAC=st.STRIDE_FRAC, MIN_VALID=st.MIN_VALID, BATCH=st.BATCH, MAP_EXT=st.MAP_EXT, OUT_SUBDIR=st.OUT_SUBDIR))
    ladder = st.footprints()
    out["footprints"] = ladder
    out["grid"] = [st.grid(1000, 700, 256, 256, 100, 100), st.grid(100, 100, 256, 256, 10, 10), st.grid(512, 512, 256, 256, 256, 256)]
    geo = _Src(_Affine(1e-5, 0, 72.0, 0, -1e-5, 26.5), _Crs(True), 4000, 3000)
    proj = _Src(_Affine(0.28, 0, 500000.0, 0, -0.30, 2900000.0), _Crs(False), 4000, 3000)
    nocrs = _Src(_Affine(0.5, 0, 0.0, 0, -0.5, 0.0), None, 100, 100)
    rotated = _Src(_Affine(0.28, 0.01, 0, 0, -0.28, 0), _Crs(False), 10, 10)
    out["metres_per_pixel"] = dict(geographic=st.metres_per_pixel(geo), projected=st.metres_per_pixel(proj), no_crs=st.metres_per_pixel(nocrs),
                                   rotated=attempt(st.metres_per_pixel, rotated))
    out["centres_latlon"] = dict(geographic=st.centres_latlon(geo, [(0, 0), (100, 200), (2000, 3000)], 256, 256), empty=st.centres_latlon(geo, [], 256, 256))
    index = dict(levels=[dict(name=f"L{i:02d}", footprint_m=f) for i, f in enumerate(ladder)])
    out["pick_level"] = {str(f): st.pick_level(index, f)["name"] for f in (50.0, 160.0, 190.0, 193.0, 200.0, 226.274, 300.0, 1000.0, 3000.0, 5120.0, 9999.0)}
    rng = np.random.default_rng(31)
    win = (rng.random((300, 300)) * 40000 + 100).astype(np.uint16)
    win_nodata = win.copy()
    win_nodata[:, :120] = 7
    win_mostly = win.copy()
    win_mostly[:, :160] = 0
    tile = {}
    for name, (w, nd) in dict(plain=(win, None), nodata_value=(win_nodata, 7), mostly_nodata=(win_mostly, None), exact_half=(win_mostly, 0)).items():
        o, frac = st.tile_to_samf_px(w, nd, None)
        tile[name] = dict(frac=frac, out=None if o is None else summ(o, step=997))
    out["tile_to_samf_px"] = tile
    with tempfile.TemporaryDirectory() as d:
        write_dir(d, ["b/x.tif", "a/y.TIF", "a/z.txt", "c.tiff"])
        out["map_files"] = st.map_files(d)

    # q02_tiles.py and paths.py cannot be imported on a CPU-only machine (rasterio, folders created at import): take their pure functions
    q02 = extract(M.q02_path, ("plan_levels", "needed_discs"), ("LEVEL_GAP", "BATCH"), dict(np=np, sat_tiles=st, N_LEVELS=6, RADIUS_M=5000.0))
    xy = np.array([[0.0, 0.0], [1000.0, 2000.0], [-500.0, 300.0], [4000.0, -1000.0], [10.0, 10.0]])
    foot = np.array([160.0, 226.274, 320.0, 452.548, 640.0])
    ladder6 = ladder[:6]
    out["q02"] = dict(LEVEL_GAP=q02.LEVEL_GAP, BATCH=q02.BATCH, plan0=q02.plan_levels(0), plan2=q02.plan_levels(2),
                      discs={str(k): q02.needed_discs(ladder6, k, xy, foot) for k in range(6)})
    paths = extract(M.paths_path, ("alt_bins", "pyramid_path"), ("ALT_BINS",), dict(os=os, re=re_module(), MAP_DIR="/maps", PYRAMID_DIR="/pyr"))
    rs = [dict(alt=a) for a in (99.9, 100, 249.99, 250, 499.9, 500, 1000, 1499, 3099, 3100, 5000)]
    out["paths"] = dict(ALT_BINS=paths.ALT_BINS, alt_bins={lab: [r["alt"] for r in rows] for lab, rows in paths.alt_bins(rs)},
                        pyramid_path=[paths.pyramid_path("/maps/s 1/a-b.tif", f) for f in (2, 4, 64)])
    return out


def re_module():
    import re
    return re


# ------------------------------------------------------------------------------------------------ UAV preparation (torch-free parts)
def case_uav(M):
    U = M.uav_query
    rng = np.random.default_rng(41)
    out = dict(consts=dict(TARGET_GSD_M=U.TARGET_GSD_M, SAMF_PX=U.SAMF_PX, TAD_TILE=U.TAD_TILE, TAD_MARGIN=U.TAD_MARGIN))
    img = (smooth(rng, 120, 150, 3.0) * 50000 + 1000).astype(np.uint16)
    valid = np.ones(img.shape, bool)
    valid[:20, :30] = False
    st = U.stretch(img, valid)
    out["stretch"] = summ(st, step=101)
    q, m, info = U.to_samf_px(img, valid, None)
    out["to_samf_px"] = dict(q=summ(q, step=499), mask_sum=int(m.sum()), info=info)
    out["inverted"] = summ(U.inverted(q, m), step=499)

    prep = extract(M.prep_v2_path, ("_window", "_cut"), ("CROP_PX",), dict(np=np))
    res = dict(gsd=0.5, n0=700.0, e0=-650.0)
    R_nadir = np.eye(3)
    ang = math.radians(12)
    R_tilt = np.array([[math.cos(ang), 0, math.sin(ang)], [0, 1, 0], [-math.sin(ang), 0, math.cos(ang)]])
    R_up = np.diag([1.0, 1.0, -1.0])
    out["window"] = dict(CROP_PX=prep.CROP_PX,
                         nadir=prep._window(res, R_nadir, 300.0), tilt=prep._window(res, R_tilt, 300.0), tilt_small=prep._window(res, R_tilt, 100.0, 64),
                         up=attempt(prep._window, res, R_up, 300.0))
    a = np.arange(36, dtype=np.uint16).reshape(6, 6) + 1
    out["cut"] = {k: prep._cut(a, *args).tolist() for k, args in dict(inside=(1, 1, 3), top_left=(-2, -2, 4), bottom_right=(4, 4, 4), outside=(10, 10, 3), fill=(-1, 2, 3, 99)).items()}
    return out


# ------------------------------------------------------------------------------------------------ Localizer helpers (no model, no GPU)
def case_locate(M):
    L = M.locate
    out = dict(meta_row=[
        L._meta_row(dict(filename="a.png", alt=300.0, yaw=0.0, pitch=None, roll=2.5, cam_fx=500.0, cam_fy=500.0, cam_cx=160.0, cam_cy=128.0, alt_takeoff_pt_dem=12.0)),
        L._meta_row(dict(filename="b.png", alt=0.0, cam_k1=0.1, alt_takeoff_pt_dem=None))])
    rng = np.random.default_rng(51)
    mu = rng.normal(size=6).astype(np.float32)
    W = rng.normal(size=(6, 3)).astype(np.float32)
    q = rng.normal(size=6)
    out["project"] = dict(vec=L._project(q, mu, W), zero=L._project(mu, mu, W))
    out["to_world"] = [L._to_world(px, py, 1000.0, 2000.0, 0.5, 256, 256) for px, py in ((127.5, 127.5), (0, 0), (255, 255), (10.25, 200.5))]
    x3 = dict(reproj_px=4.0, min_inliers=15, max_scale=1.3, max_rot=15.0)
    pq = np.stack([rng.uniform(5, 315, 60), rng.uniform(5, 250, 60)], 1).astype(np.float32)

    def similarity(scale, rot, t):
        c, s = scale * math.cos(math.radians(rot)), scale * math.sin(math.radians(rot))
        return np.array([[c, -s, t[0]], [s, c, t[1]]])

    def apply(A, p):
        return (p @ A[:, :2].T + A[:, 2]).astype(np.float32)

    mask = np.ones((256, 320), bool)
    fits = {}
    good = apply(similarity(1.1, 5.0, (40.0, 30.0)), pq)
    bad = good.copy()
    bad[:8] = rng.uniform(0, 500, (8, 2)).astype(np.float32)                       # a few outliers
    cases = dict(
        good=(pq, bad, mask, (256, 320), (400, 500)),
        masked_out=(pq, bad, np.zeros((256, 320), bool), (256, 320), (400, 500)),
        too_few_matches=(pq[:3], good[:3], None, (256, 320), (400, 500)),
        too_few_inliers=(pq, rng.uniform(0, 500, pq.shape).astype(np.float32), None, (256, 320), (400, 500)),
        implausible_scale=(pq, apply(similarity(1.6, 0.0, (10.0, 10.0)), pq), None, (256, 320), (900, 900)),
        implausible_rotation=(pq, apply(similarity(1.0, 25.0, (10.0, 10.0)), pq), None, (256, 320), (900, 900)),
        centre_outside=(pq, good, None, (256, 320), (100, 100)))
    for name, args in cases.items():
        info = L._fit_similarity(*args, x3)
        fits[name] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()} if "centre_px" not in info else \
            {**{k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items() if k != "centre_px"}, "centre_px": [round(v, 2) for v in info["centre_px"]]}
    out["fit_similarity"] = fits
    return out


CASES = dict(rule=case_rule, multicrop=case_multicrop, cfog=case_cfog, camera=case_camera, io=case_io, whiten=case_whiten,
             serve_support=case_serve_support, tiles=case_tiles, uav=case_uav, locate=case_locate)


def compute(M):
    return {area: jsonable(fn(M)) for area, fn in CASES.items()}


# ------------------------------------------------------------------------------------------------ the serve protocol transcript
PROTOCOL_HEADER = "filename,lat_sc,lon_sc,alt,yaw,pitch,roll,cam_fx,cam_fy,cam_cx,cam_cy,alt_takeoff_pt_dem\n"
PROTOCOL_ROWS = [
    "low1.png,26.1,72.2,300,0,0,0,500,500,160,128,10\n",
    "edge_low.png,26.1,72.2,999.9,0,0,0,500,500,160,128,10\n",
    "edge_high.png,26.1,72.2,1000,0,0,0,500,500,160,128,10\n",
    "high1.png,26.1,72.2,1500,0,0,0,500,500,160,128,10\n",
    '"has,comma.png",26.1,72.2,120,352,-4,1,500,500,160,128,\n',
    "missing_alt.png,26.1,72.2,,0,0,0,500,500,160,128,10\n",
    "nan_alt.png,26.1,72.2,nan,0,0,0,500,500,160,128,10\n",
    "bad_cx.png,26.1,72.2,300,0,0,0,500,500,160,abc,10\n",
    "short_row.png,26.1\n",
    "\n",
    ",26.1,72.2,300,0,0,0,500,500,160,128,10\n",
    "boom.png,26.1,72.2,300,0,0,0,500,500,160,128,10\n",
    "alt_100.png,26.1,72.2,100,0,0,0,500,500,160,128,10\n",
    "low_after_bad.png,26.1,72.2,0,0,0,0,500,500,160,128,10\n",
]


def protocol_transcript(run_module, header=PROTOCOL_HEADER, rows=PROTOCOL_ROWS):
    """stdout and stderr of `run.main(["serve"])` with stub pipelines, as one text. The stubs answer from the file name only."""
    class Fix:
        def __init__(self, lat, lon, confidence):
            self.lat, self.lon, self.confidence = lat, lon, confidence

    class Low:
        def localize_one(self, path, meta):
            if meta["filename"] == "boom.png":
                raise RuntimeError("boom")
            return Fix(10.0 + len(meta["filename"]) / 100.0, 72.5, 0.5 + len(meta["filename"]) / 100.0)

    class High:
        def localize_one(self, path, meta):
            return None if meta["filename"].startswith("high") else Fix(30.0, 70.0, 0.25)

    out, err = stdio.StringIO(), stdio.StringIO()
    old = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = out, err
    try:
        rc = run_module.main(["serve"], loaded={"low": Low(), "high": High()}, stdin=stdio.StringIO(header + "".join(rows)))
    finally:
        sys.stdout, sys.stderr = old
    return f"--- stdout ---\n{out.getvalue()}--- stderr ---\n{err.getvalue()}--- exit {rc} ---\n"


def load_run():
    import importlib.machinery
    import importlib.util
    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    loader = importlib.machinery.SourceFileLoader("run_entry_golden", str(CODE / "run"))
    spec = importlib.util.spec_from_loader("run_entry_golden", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ writing and comparing goldens
def dump(path, data):
    """One top-level key per line, so a reviewed diff shows which case moved."""
    body = ",\n".join(f" {json.dumps(k)}: {json.dumps(v, separators=(',', ':'))}" for k, v in data.items())
    Path(path).write_text("{\n" + body + "\n}\n", encoding="utf-8")


def mismatches(actual, expected, path="", out=None):
    """Differences between two JSON-able trees: exact for ints, strings, bools and None; allclose for floats (NaN equals NaN)."""
    out = [] if out is None else out
    if len(out) >= 20:
        return out
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            out.append(f"{path}: keys {sorted(actual) if isinstance(actual, dict) else type(actual).__name__} != {sorted(expected)}")
            return out
        for k in expected:
            mismatches(actual[k], expected[k], f"{path}/{k}", out)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            out.append(f"{path}: length {len(actual) if isinstance(actual, list) else type(actual).__name__} != {len(expected)}")
            return out
        for i, (a, e) in enumerate(zip(actual, expected)):
            mismatches(a, e, f"{path}[{i}]", out)
    elif isinstance(expected, float):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)) or not np.isclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=True):
            out.append(f"{path}: {actual!r} != {expected!r}")
    elif type(actual) is not type(expected) or actual != expected:
        out.append(f"{path}: {actual!r} != {expected!r}")
    return out
