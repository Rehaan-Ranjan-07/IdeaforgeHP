"""Per-frame Localizer: one frame in, one answer out, all in memory (nothing is written outside /tmp, nothing is
carried between frames).

Reproduces the validated batch pipeline per frame:

    eval/q01b_queries_direct.py   frame preprocessing (prep_v2) -> north-up tile -> 256 px query (+ inverted) -> 8-bit frame
    eval/q04_vote_cfog.py         square search (SAMF + Config A, whitened), multi-crop vote, CFOG rerank, refine
    eval/x3_rerank.py             MINIMA-ELoFTR on CFOG's top 10, similarity fit
    eval/score_frozen.py          frozen R2na_x3 answer rule (legacy); F'': X3 valid fit, X4, E0 with B, a-contrario confidence

D is this path; B is the second back-end (b_client.py); X3 is the matcher check, X4 the free-attitude pose refinement,
E0 the combination of D's and B's answers (see low_alt/__init__.py). Constants come from constants.json. Everything
loaded at start-up (models, map pyramid, tile banks, whitening, matcher) is immutable, so a frame cannot change it or
learn from it (each image is answered on its own).
"""
import json
import math
import os
import sys
import time

import cv2
import numpy as np

from . import circle, config
from . import f2 as F2
from . import serve_support as S
from .rule import Rule

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = HERE                         # constants.json and rule/ are in this folder.
SRC_ORDER = ("sq", "vote", "sq2", "vote2")


class Fix:
    """One answer: WGS84 lat, lon and a confidence."""

    def __init__(self, lat, lon, confidence):
        self.lat, self.lon, self.confidence = lat, lon, confidence


def warn_stub_once():
    """No-op; nothing calls it."""


def _log(msg):
    print(msg, file=sys.stderr, flush=True)


def _meta_row(meta):
    """Return the pipeline's metadata dict (eval/common.rows): missing numbers become 0.0, a missing take-off height NaN."""
    d = dict(filename=meta["filename"])
    for k in ("alt", "yaw", "pitch", "roll", "cam_fx", "cam_fy", "cam_cx", "cam_cy", "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2"):
        v = meta.get(k)
        d[k] = float(v) if v else 0.0
    t = meta.get("alt_takeoff_pt_dem")
    d["alt_takeoff_pt_dem"] = float("nan") if t is None else float(t)
    return d


def _project(q, mu, W):
    """Project one raw query vector through a level's (mu, W), L2-normalised (q04_vote_cfog._project_query)."""
    y = (np.asarray(q, np.float32) - mu) @ W
    return (y / max(float(np.linalg.norm(y)), 1e-12)).astype(np.float32)


def _opt(part=""):
    """Return whether latency option `part` is on (batching, overlapped map reads, larger matmul chunks, smooth FFT sizes).

    GEOLOC_OPT=0 restores the unoptimised path for A/B checks; GEOLOC_OPT_<PART>=0/1 (SEARCH, EMB, X3, FFT) overrides one part."""
    v = os.environ.get("GEOLOC_OPT_" + part) if part else None
    if v is not None:
        return v != "0"
    if os.environ.get("GEOLOC_OPT", "1") == "0":
        return False
    # EMB is NOT answer-exact: batch size changes fp16 kernels and moved two answers by 0.5 m and 1.1 m.
    # FFT gave no measurable gain. Both are off unless GEOLOC_OPT_EMB=1 / GEOLOC_OPT_FFT=1.
    return part not in ("EMB", "FFT")


def _load_levels(d):
    """Load every tile-bank level (.npz) in folder d, ordered by footprint."""
    names = sorted(f for f in os.listdir(d) if f.endswith(".npz"))
    lv = [np.load(os.path.join(d, f)) for f in names]
    return [lv[j] for j in np.argsort([float(L["footprint_m"]) for L in lv])]


# X3 (eval/x3_rerank.py)
def _to_world(px, py, ce, cn, g, w, h):
    """Convert a pixel of a north-up w x h crop at g m/px centred on (ce, cn) to map (E, N)."""
    return ce + (px - (w - 1) / 2) * g, cn + ((h - 1) / 2 - py) * g


def _fit_similarity(pq, ps, q_mask, q_shape, s_shape, x3):
    """Fit a RANSAC similarity to one candidate's matches; the result has `centre_px` for a valid fit, else `reason`."""
    info = dict(matches=int(len(pq)))
    if q_mask is not None and len(pq):
        keep = q_mask[pq[:, 1].astype(int).clip(0, q_shape[0] - 1), pq[:, 0].astype(int).clip(0, q_shape[1] - 1)]
        pq, ps = pq[keep], ps[keep]
        info["matches"] = int(len(pq))
    if len(pq) < 4:
        return dict(info, inliers=0, reason="too few matches")
    M, inl = cv2.estimateAffinePartial2D(pq, ps, method=cv2.RANSAC, ransacReprojThreshold=x3["reproj_px"], maxIters=10000, confidence=0.999)
    info["inliers"] = int(inl.sum()) if inl is not None else 0
    if inl is not None:                                                  # F'' (X4 input): the inlier pairs.
        info["_inl"] = (pq[inl.ravel() == 1], ps[inl.ravel() == 1])
    if M is None or info["inliers"] < x3["min_inliers"]:
        return dict(info, reason="too few inliers")
    A = M[:2, :2]
    scale = math.sqrt(abs(np.linalg.det(A)))
    rot = math.degrees(math.atan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1]))
    c = M @ np.array([(q_shape[1] - 1) / 2, (q_shape[0] - 1) / 2, 1.0])
    info.update(scale=float(scale), rot=float(rot))
    if not (1 / x3["max_scale"] <= scale <= x3["max_scale"]) or abs(rot) > x3["max_rot"]:
        return dict(info, reason="implausible scale/rotation")
    if not (0 <= c[0] < s_shape[1] and 0 <= c[1] < s_shape[0]):
        return dict(info, reason="centre outside crop")
    info["centre_px"] = (float(c[0]), float(c[1]))
    return info


class Localizer:
    """Per-frame localiser: load() once before READY, then localize_one() for each frame."""

    def __init__(self):
        self.last = {}                      # Last frame's intermediate results (pipeline_low's log line, tests).

    def load(self):
        """Check the map artefacts, set the environment, and load models, tile banks and B (if eager); return self."""
        c = self.c = json.load(open(os.path.join(CODE_DIR, "constants.json")))
        f2 = self.f2 = F2.settings()
        models, pre = config.MODELS, config.PREPROCESS
        # 2.3.0: the map artefacts come from code/preprocess; serve only checks them (anything essential missing raises here,
        # before any model is loaded, and pipeline_low answers no_match for every low-altitude frame)
        from . import assets
        assets.require(pre, config.MAP, _log, f2["b"]["index_subdir"] if (f2.get("b") or {}).get("on") else None)
        # Environment read by the preprocessing and embedder modules at import.
        if f2["mode"] == "f2":                    # F'': the finalised preprocessing (own thermal / MaDCoW / DEM steps), SAMF-D1.
            for k in ("GEOLOC_PREP_THERMAL", "GEOLOC_PREP_MADCOW", "GEOLOC_PREP_MADCOW_IMPL"):
                os.environ.pop(k, None)
            os.environ.update(f2["prep"])
            os.environ["GEOLOC_PREP_FINAL"] = os.path.join(HERE, "third_party", "final_prep")
            if f2["samf"] == "d1":
                os.environ["GEOLOC_SAMF_IMPL"] = "d1"
        else:
            os.environ.pop("GEOLOC_PREP_FINAL", None)
            os.environ.pop("GEOLOC_SAMF_IMPL", None)
            os.environ.update(c["prep"])
        os.environ["GEOLOC_PREP_THERMAL_CKPT"] = os.path.join(models, "thermal", "restormer_thermal_merged.pth")
        os.environ["TORCH_HOME"] = os.path.join(models, "torch")
        os.environ["GEOLOC_CONFIGA_CKPT"] = os.path.join(models, "configA", "ckpt_best.pth")
        os.environ["SAMF_MATCHER_REPOS"] = os.path.join(models, "minima", "repos")
        os.environ["SAMF_MATCHER_WEIGHTS"] = os.path.join(models, "minima", "weights")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.pop("GEOLOC_PREP_CACHE", None)            # Serve is read-only: no frame cache.
        dem = config.DEM                                     # <models>/dem, shared with high_alt.
        if os.path.isdir(dem) and any(f.lower().endswith((".tif", ".tiff")) for f in os.listdir(dem)):
            os.environ["GEOLOC_PREP_DEM"] = dem
        else:
            os.environ.pop("GEOLOC_PREP_DEM", None)

        import torch
        from . import cfog as C, multicrop, prep_v2, sat_tiles, uav_query as U, matchers
        from .configa_dinov2_embed import ConfigADinov2Embedder
        from .samf_embed import SamfEmbedder
        from .whiten import load_whiten, whiten_rows
        self.C, self.multicrop, self.prep, self.sat_tiles, self.U = C, multicrop, prep_v2, sat_tiles, U
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tad = U.load_tad(os.path.join(models, "samf"))

        # Map scenes, their pyramid copies and the working projection.
        self.maps = S.map_files(config.MAP)
        if not self.maps:
            raise FileNotFoundError(f"no GeoTIFF under {config.MAP}")
        self.srcs = S.open_maps(self.maps, config.MAP, os.path.join(pre, "pyramid"))
        self.crs = S.map_crs(self.maps)
        lad, lad_mode = self._ladder(c, pre)
        self.rr = C.Reranker(self.srcs, margin=c["cfog_margin"], scale=c["cfog_scale"], device=self.device,
                             read_workers=c["read_workers"], oversample=c["oversample"], ladder=lad, ladder_mode=lad_mode)

        self._check_manifest(pre, f2)
        # Tile banks (one per retrieval model, same footprint ladder), whitened once with the transforms learned in preprocessing.
        main = _load_levels(os.path.join(pre, "samf", "tiles"))
        second = _load_levels(os.path.join(pre, "cfga", "tiles"))
        self.lv_foot = np.array([float(L["footprint_m"]) for L in main])
        if not np.allclose([float(L["footprint_m"]) for L in second], self.lv_foot):
            raise RuntimeError("SAMF and Config A tile banks have different ladders")
        self.banks = []
        for name, levels, prefix, model in (
                ("primary", main, c["whiten"]["prefix_primary"], SamfEmbedder(os.path.join(models, "samf"), contrast=float(os.environ.get("GEOLOC_SAMF_CONTRAST", c.get("samf_contrast", 3.0))))),
                ("second", second, c["whiten"]["prefix_second"], ConfigADinov2Embedder(models, checkpoint_path=os.environ["GEOLOC_CONFIGA_CKPT"]))):
            B = dict(name=name, model=model, xy=[L["utm"] for L in levels], whiten=[None] * len(levels))
            # 2.5.0: with the circle export the bank stays on disk; _search maps one level per search and reads only the circle's rows.
            disk = circle.d_levels(pre, c, prefix, [(os.path.basename(L.fid.name), float(L["footprint_m"])) for L in levels],
                                   [len(xy) for xy in B["xy"]])
            B["emb"] = disk or [L["emb"] for L in levels]
            n_fit = 0
            for k in range(len(levels)):
                p = os.path.join(pre, "whiten", f"{prefix}_L{k:02d}.npz")
                if os.path.exists(p):
                    mu, W = load_whiten(p)
                    B["whiten"][k] = (mu, W)
                    if not disk:
                        B["emb"][k] = whiten_rows(B["emb"][k], mu, W)  # Shared with circle.export_d: same numbers.
                    n_fit += 1
            _log(f"bank {name!r}: {len(levels)} levels, {n_fit} whitened, rest raw, "
                 + ("per-frame circle reads from " + os.path.join(pre, circle.SUBDIR) if disk else "all in RAM"))
            self.banks.append(B)
        self.matcher = matchers.load(c["x3"]["matcher"], device=self.device)
        self.rule = Rule(os.path.join(CODE_DIR, c["rule"])) if f2["answer"] != "x3_valid" else None
        _log(f"Localizer ready on {self.device}: {len(self.maps)} map file(s), DEM {'on' if prep_v2.DEM_ON else 'off'}, "
             f"{len(self.lv_foot)} tile levels ({self.lv_foot[0]:.0f}-{self.lv_foot[-1]:.0f} m)")
        self._preload()
        if os.environ.get("GEOLOC_WARMUP", "1") != "0":
            self._warmup()
        self.b = None
        self._b_args = (pre, models, f2)
        self._b_state = "idle" if (f2.get("b") or {}).get("on") else "off"
        if self._b_state == "idle" and f2["b"].get("start", "lazy") == "eager":
            self._b_boot()                                          # Start-up work before READY (untimed).
        return self

    @staticmethod
    def _ladder(c, pre):
        """Return (Ladder or None, mode) for the Reranker (1.2.0). Mode: GEOLOC_LOW_LADDER, else speed.json ladder.use; off
        unless grey or cfog. The levels are memory-mapped (np.load mmap_mode='r'): nothing is read into RAM here, a frame
        pages in only the windows it crops (clean file pages the kernel can drop again), so the ladder's size on disk does
        not count against the 12 GB. Missing or unreadable ladder -> a log line and the original map reads."""
        from . import ladder as LD
        mode = os.environ.get("GEOLOC_LOW_LADDER", LD.settings()["use"]).strip().lower()
        if mode not in ("grey", "cfog"):
            return None, "off"
        try:
            return LD.Ladder.load(os.path.join(pre, LD.SUBDIR), log=_log), mode
        except Exception as e:  # noqa: BLE001  (optional speed-up: fall back to the original reads)
            _log(f"map ladder not usable ({type(e).__name__}: {e}); CFOG windows are read from the map")
            return None, "off"

    def _preload(self):
        """Load before READY what the first frame used to load lazily (1.2.0; the same objects, so the same answers): the DEM
        tiles (prep_v2._demblock reads them fully), the vendored nadir / MaDCoW modules, and each CFOG reader thread's own
        handles on the map scenes (cfog._thread_srcs). Start-up is untimed; the first frame was not."""
        t0 = time.perf_counter()
        done = []
        steps = [("final prep", self.prep._final)] if getattr(self.prep, "FINAL", "") else [
            ("dem", lambda: self.prep._demblock() if self.prep.DEM_ON else None), ("nadir", self.prep._nadir),
            ("tirpp", self.prep._tirpp)]
        for name, fn in steps:
            try:
                fn()
                done.append(name)
            except Exception as e:  # noqa: BLE001  (the first frame will retry and report it)
                _log(f"preload {name} skipped: {type(e).__name__}: {e}")
        pool = self.rr._pool
        if pool is not None:
            import threading
            n = self.rr.read_workers
            gate = threading.Barrier(n, timeout=60)

            def opener():                    # One job per thread: the barrier prevents a thread from taking two.
                self.C._thread_srcs(self.srcs)
                gate.wait()
            try:
                for f in [pool.submit(opener) for _ in range(n)]:
                    f.result(timeout=120)
                done.append(f"{n} reader threads")
            except Exception as e:  # noqa: BLE001
                _log(f"preload reader threads skipped: {type(e).__name__}: {e}")
        _log(f"preloaded {', '.join(done) or 'nothing'} in {time.perf_counter() - t0:.1f} s")

    def _start_b(self, pre, models, f2):
        """Start B's back-end worker (F'', 2.1.0) and return its client, or None: off in legacy mode, no B index in
        <preprocess>/low_alt/B, or a failed start (the frames then get D's answer alone). B's two tile indexes are built by
        code/preprocess (b_index.build, 2.4.0) and checked by assets.require."""
        bc = f2.get("b") or {}
        if not bc.get("on"):
            return None
        try:
            from .b_client import BClient
            bdir = os.path.join(pre, bc["index_subdir"])
            i1, i2 = os.path.join(bdir, "idx_d1"), os.path.join(bdir, "idx_cfga")
            if not (os.path.isdir(i1) and os.path.isdir(i2)):
                _log(f"B back-end off: no tile indexes in {bdir} (idx_d1, idx_cfga)")
                return None
            from .b_index import pipe_config
            cfg = pipe_config(models, i1, i2, radius_m=self.c["radius_m"], budget_s=bc["budget_s"])    # = the config of the index build.
            import tempfile
            fd, path = tempfile.mkstemp(prefix="b_cfg_", suffix=".json", dir=config.SCRATCH)
            with os.fdopen(fd, "w") as fh:
                json.dump(cfg, fh)
            t0 = time.perf_counter()
            b = BClient(path, sorted(self.maps))
            _log(f"B back-end ready in {time.perf_counter() - t0:.0f} s (overlap {'on' if bc['overlap'] else 'off'})")
            return b
        except Exception as e:  # noqa: BLE001
            _log(f"B back-end off ({type(e).__name__}: {e}); D answers alone")
            return None

    def _b_boot(self):
        """Start B's worker (blocks until it is ready or has failed). eager: from load(); lazy: from a background thread."""
        self._b_state = "starting"
        b = self._start_b(*self._b_args)
        self.b = b
        self._b_state = "ready" if b is not None else "off"
        evt = getattr(self, "_b_evt", None)
        if evt is not None:
            evt.set()                                               # 3.4.0: wake a frame waiting in _b_collect.

    def _b_client(self):
        """Return B's client if it is ready, else None (never blocks). Lazy start (default; `b.start` in f2.json / GEOLOC_B_START):
        the first low-altitude frame starts the worker in the background at the start of localize_one (3.4.0), so B never loads for
        high-altitude frames and its start-up overlaps that frame's preprocessing, retrieval and matching. With `b.wait_on_start`
        (3.4.0, default), a frame that arrives while B is starting waits for it in _b_collect within its own time budget; without it
        (2.1.1), D answers such frames alone. Eager start (3.3.0, GEOLOC_B_START=eager): the worker is started in load()."""
        b = getattr(self, "b", None)
        if b is not None:
            return None if b.dead else b
        if getattr(self, "_b_state", "off") == "idle":
            import threading
            self._b_evt = threading.Event()
            self._b_state = "starting"
            _log("B back-end: starting in the background (first low-altitude frame)"
                 + ("; frames wait for it within their time budget" if self._b_waits() else "; frames use D alone until it is ready"))
            threading.Thread(target=self._b_boot, name="b_boot", daemon=True).start()
        return None

    def _b_waits(self):
        """Return True while B's worker is starting and frames should wait for it (3.4.0, f2.json b.wait_on_start)."""
        return getattr(self, "_b_state", "off") == "starting" and bool((getattr(self, "f2", {}).get("b") or {}).get("wait_on_start", False))

    def _b_request(self, m, grey_m, mask, bg, off_e, off_n, foot, Pe, Pn):
        """Build B's request: the 8-bit match frame, its geometry, the search centre and both models' query embeddings."""
        return dict(alt=float(m["alt"]), cam_fx=float(m["cam_fx"]), grey_match=(np.clip(grey_m, 0, 1) * 255 + 0.5).astype("uint8"),
                    mask=np.asarray(mask, bool), gsd_m=float(bg), offset_e_m=float(off_e), offset_n_m=float(off_n),
                    footprint_m=float(foot), search_e=float(Pe), search_n=float(Pn),
                    q={"d1": np.stack([self.banks[0]["qemb"], self.banks[0]["qinv"]]).astype(np.float32),
                       "configa": np.stack([self.banks[1]["qemb"], self.banks[1]["qinv"]]).astype(np.float32)})

    def _b_collect(self, req, sent, t_start, limit, trace):
        """Return B's reply for this frame (submitted early when overlapped, else now with the remaining time), or None.
        3.4.0: while B's worker is starting (lazy start, b.wait_on_start), wait for it at most until only B's minimum budget plus its
        margins remains, then submit with the remaining time."""
        if getattr(self, "b", None) is None and req is not None and self._b_waits():
            bc = self.f2["b"]
            evt = getattr(self, "_b_evt", None)
            wait = limit - (time.perf_counter() - t_start) - 4.0 - float(bc["safety_s"]) - float(bc["min_budget_s"])
            if evt is not None and wait > 0:
                tw = time.perf_counter()
                evt.wait(wait)
                trace.setdefault("seconds", {})["b_start_wait"] = time.perf_counter() - tw
            sent = False
            if getattr(self, "b", None) is None:
                trace["b_skipped"] = "B still starting"
        b = getattr(self, "b", None)
        if b is None or b.dead or req is None:
            return None
        bc = self.f2["b"]
        ts = time.perf_counter()
        if not sent:
            left = limit - (ts - t_start)
            budget = min(float(bc["budget_s"]), left - 4.0 - float(bc["safety_s"]))      # ~4 s for B's shortlist + CFOG order.
            if budget < float(bc["min_budget_s"]):
                trace["b_skipped"] = f"{left:.1f} s left"
                return None
            req["budget_s"] = budget
            if not b.submit(req):
                return None
        rep = b.collect(limit - (time.perf_counter() - t_start))
        trace.setdefault("seconds", {})["b_wait"] = time.perf_counter() - ts
        if rep is None:
            trace["b_skipped"] = "no reply in time"
        else:
            trace["b"] = {k: v for k, v in rep.items() if k != "trace"}
        return rep

    @staticmethod
    def _check_manifest(pre, f2):
        """Check that the tile banks were built with the SAMF variant this process loads (2.0.0: D1 or the paper's; a 1.x
        manifest means the paper's)."""
        path = os.path.join(pre, "map_manifest.json")
        if not os.path.exists(path):
            return
        built = (json.load(open(path)).get("retrieval") or {}).get("samf", "paper")
        want = "d1" if f2["samf"] == "d1" else "paper"
        if built != want:
            raise RuntimeError(f"tile banks in {pre} were built with the {built} SAMF but this run loads the {want} one "
                               f"(GEOLOC_LOW_MODE={f2['mode']}): run code/preprocess again, or set GEOLOC_LOW_MODE to match")

    def _warmup(self):
        """Run every network once on dummy data of production shapes so the first frame skips CUDA/cuDNN/cuFFT init and pool growth."""
        import torch
        t0 = time.perf_counter()
        try:
            d = np.full((256, 256), 0.5, np.float32)
            for B in self.banks:
                B["model"].queries([d, d])
                B["model"].queries([d] * 6)
            rs = np.random.RandomState(0)
            self.matcher.match((rs.rand(320, 320) * 255).astype(np.uint8), rs.randint(0, 255, (512, 512, 3)).astype(np.uint8), np.ones((320, 320), bool))
            if getattr(self.prep, "THERMAL", False):
                self.prep._thermal()(rs.randint(2000, 4000, (256, 320)).astype(np.uint16))
            dev = self.device
            with torch.no_grad():
                Fw = self.C.cfog_t(torch.rand(8, 160, 160, device=dev))
                Fq = self.C.cfog_t(torch.rand(1, 96, 96, device=dev))[0]
                self.C.ncc_t(Fq, Fw, None)
            if dev == "cuda":
                torch.cuda.synchronize()
        except Exception as e:                                              # noqa: BLE001  (a failed warm-up must not stop start-up)
            _log(f"warm-up skipped: {e!r}")
        _log(f"warm-up {time.perf_counter() - t0:.1f} s")

    @staticmethod
    def _scored(emb_level, cand, q, qi, chunk=256):
        """Return the dot product of each L2-normalised candidate row with q; the maximum with qi when qi is given."""
        s = np.empty(len(cand), np.float32)
        if _opt("SEARCH"):                           # Larger chunks, both polarities in one matmul (rows are independent).
            chunk = 2048
            Q = (q[:, None] if qi is None else np.stack([q, qi], 1)).astype(np.float32)
        for i in range(0, len(cand), chunk):
            e = np.array(emb_level[cand[i:i + chunk]], np.float32)
            e /= np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-12)
            if _opt("SEARCH"):
                s[i:i + chunk] = (e @ Q).max(1)
                continue
            si = e @ q
            if qi is not None:
                si = np.maximum(si, e @ qi)
            s[i:i + chunk] = si
        return s

    def _search(self, B, k, q, qi, ce, cn, k_out, reach=False):
        """Return the top k_out NMS-distinct tiles of level k centred in the search circle around (ce, cn), scored with both
        polarities, and the number of candidates."""
        xy = B["xy"][k]
        cand = np.where(np.hypot(xy[:, 0] - ce, xy[:, 1] - cn) <= self.c["radius_m"] + self.lv_foot[k] / 2)[0]
        if not len(cand):
            return [], 0
        wh = B["whiten"][k]
        if wh is not None:
            mu, W = wh
            q = _project(q, mu, W)
            qi = _project(qi, mu, W) if qi is not None else None
        emb = B["emb"][k]
        if isinstance(emb, str):                     # 2.5.0: map this level for this search only; unmapped once emb is released.
            emb = circle.open_rows(emb)
        s = self._scored(emb, cand, q, qi)
        del emb
        srt = np.argsort(-s)
        if reach:                                    # F'': suppress only inside a kept tile's CFOG reach.
            keep = srt[F2.nms_reach(xy[cand[srt]], self.c["cfog_margin"] * self.lv_foot[k], k_out)]
        else:
            keep = srt[S.nms(xy[cand[srt]], self.c["nms_frac"] * self.lv_foot[k], k=k_out)]
        return [dict(centre_e=float(xy[cand[j], 0]), centre_n=float(xy[cand[j], 1]), score=float(s[j]),
                     tile_side=float(self.lv_foot[k]), level=k) for j in keep], len(cand)

    def localize_one(self, image_path, meta, max_seconds=None):
        """Return a Fix, or None for no_match. `meta` is io.parse_row's dict; ground truth is never read."""
        c, U, multicrop, C = self.c, self.U, self.multicrop, self.C
        t_start = time.perf_counter()
        limit = max_seconds if max_seconds is not None else c.get("max_seconds", config.PER_IMAGE_SECONDS)   # 3.1.0: the full 30 s limit.
        trace = self.last = dict(seconds={})
        self._b_client()                                                    # 3.4.0: the first low frame starts B here, so its start-up overlaps D's whole frame.
        m = _meta_row(meta)
        centre = (float(meta["lat_sc"]), float(meta["lon_sc"]))              # The only position known before matching.

        # Frame preprocessing (q01b_queries_direct.main).
        ts = time.perf_counter()
        if self.prep.FINAL:                                                 # F'': finalised chain with its own DEM gate (anchor = centre).
            tile, valid, geo, tile_m = self.prep.nadir_crop_final(image_path, m, centre)
            dem = dict(dem_w=geo["dem_w"], dem_dz=geo["dem_dz"], dem_h=geo["dem_h"], branch=geo["prep_branch"])
        else:
            gmeta, dem = self.prep.dem_meta(m, centre) if self.prep.DEM_ON else (m, {})
            tile, valid, geo, tile_m = self.prep.nadir_crop_v2(image_path, gmeta)
        rot, rm = S.north_up(tile.astype(np.float32), valid, geo["bearing"])
        q, qm, info = U.to_samf_px(rot, rm, self.tad)
        assert info["tad_down"] == 0 and info["tad_up"] == 0 and info["pre_pool_px"] == 320, info
        qi = U.inverted(q, qm)
        rot_m, _ = S.north_up(tile_m.astype(np.float32), valid, geo["bearing"])
        grey = S.quantize8(U.stretch(rot, rm))                              # Frame as the batch pipeline stored it (8-bit).
        grey_m = S.quantize8(U.stretch(rot_m, rm))
        mask, bg = rm, geo["footprint_m"] / rot.shape[0]
        foot = float(geo["footprint_m"])
        off_e, off_n = float(geo["offset_e_m"]), float(geo["offset_n_m"])
        trace["seconds"]["prep"] = time.perf_counter() - ts
        trace.update(grey=grey, grey_m=grey_m, mask=mask, bg=bg, q=q, qi=qi, geo=geo, dem=dem)

        # Query embeddings: both polarities, both models.
        ts = time.perf_counter()
        for B in self.banks:
            if _opt("EMB"):                                                 # One batch for both polarities.
                e2 = S.unit(B["model"].queries([q, qi]))
                B["qemb"], B["qinv"] = e2[0], e2[1]
            else:
                B["qemb"] = S.unit(B["model"].queries([q]))[0]
                B["qinv"] = S.unit(B["model"].queries([qi]))[0]
        trace["seconds"]["embed"] = time.perf_counter() - ts

        # Stage 1: search, vote and CFOG rerank (q04_vote_cfog loop body).
        k = int(np.argmin(np.abs(np.log(self.lv_foot / foot))))
        T = float(self.lv_foot[k])
        pe, pn = S.to_utm(centre[0], centre[1], self.crs)
        Pe, Pn = pe + off_e, pn + off_n                                     # Search circle centre on the tile grid.
        b_req = b_sent = None
        b_cli = self._b_client()
        if b_cli is not None or self._b_waits():                            # 3.4.0: while B starts, the request is kept for _b_collect.
            b_req = self._b_request(m, grey_m, mask, bg, off_e, off_n, foot, Pe, Pn)
            if b_cli is not None and self.f2["b"]["overlap"]:               # B works while D votes, reranks and matches.
                b_req["budget_s"] = float(self.f2["b"]["budget_s"])
                b_sent = b_cli.submit(b_req)
        grey_cfog = S.flatfield(grey_m, mask, c["flatfield"]) if c["flatfield"] > 0 else grey_m
        Hm, Wm = grey.shape[0] * bg, grey.shape[1] * bg
        K_SQ, K_VOTE = c["k_sq"], c["k_vote"]
        self.rr.reset_stats()
        deadline = (time.perf_counter() + c["cfog_deadline_s"]) if c.get("cfog_deadline_s", 0) > 0 else None

        ts = time.perf_counter()
        nr = self.f2["nms_reach"]
        reach = bool(nr["on"]) and float(m["alt"]) < nr["max_alt_m"]       # Original altitude, as in q04 (Q["alt"]).
        trace["nms_reach"] = reach
        found = [self._search(B, k, B["qemb"], B["qinv"], Pe, Pn, max(K_SQ, K_VOTE), reach) for B in self.banks]
        sqs = [f[0] for f in found]
        sq, n_cand = found[0]
        trace["seconds"]["search"] = time.perf_counter() - ts

        ts = time.perf_counter()
        k2 = max(0, k - c["level_gap"])
        vts, offs = [[] for _ in self.banks], []
        if k2 != k:
            T2 = float(self.lv_foot[k2])
            maskf = mask.astype(np.float32)
            crops, cmasks = [], []
            for oe, on in multicrop.crop_grid(Wm, Hm, T2):
                mm = multicrop.cut(maskf, bg, oe, on, T2, T2, 32, 32, cv2.INTER_LINEAR)
                if mm.mean() < multicrop.MIN_VALID:
                    continue
                cg = multicrop.cut(grey, bg, oe, on, T2, T2, c["crop_px"], c["crop_px"], clip=(0, 1))
                cm = multicrop.cut(maskf, bg, oe, on, T2, T2, c["crop_px"], c["crop_px"], cv2.INTER_LINEAR) > 0.5
                cg[~cm] = 0.0
                crops.append(cg)
                cmasks.append(cm)
                offs.append((oe, on))
            if crops:
                crops_inv = [U.inverted(cr, cmk) for cr, cmk in zip(crops, cmasks)]
                for b, B in enumerate(self.banks):
                    if _opt("EMB"):                                         # All crops, both polarities, one batch.
                        both = S.unit(B["model"].queries(crops + crops_inv))
                        e, ei = both[:len(crops)], both[len(crops):]
                    else:
                        e = S.unit(B["model"].queries(crops))
                        ei = S.unit(B["model"].queries(crops_inv))
                    lists = [sqs[b][:K_VOTE]] + [self._search(B, k2, e[j], ei[j], Pe + offs[j][0], Pn + offs[j][1], K_VOTE, reach)[0]
                                                 for j in range(len(crops))]
                    vts[b] = multicrop.vote(lists, [(0.0, 0.0)] + offs, T, T2, k_out=K_SQ)
        vt = vts[0]
        n_crops = len(offs)
        trace["seconds"]["vote"] = time.perf_counter() - ts

        ts = time.perf_counter()
        sources = [("sq", sq), ("vote", vt), ("sq2", sqs[1]), ("vote2", vts[1])]
        cands = [dict(d, src=s, src_rank=r) for s, L in sources for r, d in enumerate(L[:K_SQ])]
        if c["dedupe"] > 0 or deadline is not None:
            cands = sorted(cands, key=lambda d: (d["src_rank"], SRC_ORDER.index(d["src"])))
        if c["dedupe"] > 0:
            kept = []
            for d in cands:
                if all(np.hypot(d["centre_e"] - o["centre_e"], d["centre_n"] - o["centre_n"]) > c["dedupe"] * T for o in kept):
                    kept.append(d)
            cands = kept
        for j, d in enumerate(cands):
            d.update(cid=j, tile_side=T)
        top = []
        if cands:
            full = self.rr(cands, grey_cfog, w_desc=c["w_desc"], q_mask=mask, q_gsd=bg, deadline=deadline)
            for d in sorted(full, key=lambda x: -x["peak"]):
                if all(np.hypot(d["centre_e"] - o["centre_e"], d["centre_n"] - o["centre_n"]) > c["cfog_nms_frac"] * T for o in top):
                    top.append(d)
        trace["seconds"]["cfog"] = time.perf_counter() - ts

        ts = time.perf_counter()
        refined = []
        if top:
            sq_q = multicrop.cut(grey_cfog, bg, 0.0, 0.0, T, T, c["crop_px"], c["crop_px"], clip=(0, 1))
            back = {d["cid"]: d for d in self.rr([cands[d["cid"]] for d in top[:c["refine_top"]]], sq_q, w_desc=c["w_desc"], deadline=deadline)}
            refined = [back.get(d["cid"], d) for d in top[:c["refine_top"]]]
        trace["seconds"]["refine"] = time.perf_counter() - ts
        trace["cfog_stats"] = dict(self.rr.stats)                           # 1.2.0: t_read / t_gpu / windows / source (cfog + refine).
        if not refined:
            trace["reason"] = "no candidates"
            return self._decide(m, False, None, 0.0, None, None, b_req, b_sent, t_start, limit, trace, None)
        w = refined[0]
        x1 = dict(peak=float(top[0].get("peak", np.nan)), psr=float(top[0].get("psr", np.nan)), shift_m=float(w.get("shift_m", 0.0)),
                  margin=float(top[0].get("peak", np.nan) - (top[1]["peak"] if len(top) > 1 else -1.0)),
                  winner_score=float(cands[w["cid"]]["score"]), winner_src=cands[w["cid"]]["src"],
                  winner_src_rank=int(cands[w["cid"]]["src_rank"]), n_crops=n_crops, level_m=T, n_cands=n_cand)
        ref = {d["cid"]: d for d in refined}
        s1 = [dict(rank=r, src=cands[d["cid"]]["src"], src_rank=int(cands[d["cid"]]["src_rank"]),
                   centre_e=float(ref.get(d["cid"], d)["centre_e"]), centre_n=float(ref.get(d["cid"], d)["centre_n"]),
                   peak=float(d.get("peak", np.nan)), psr=float(d.get("psr", np.nan)), score=float(cands[d["cid"]]["score"]))
              for r, d in enumerate(top[:c["stage1_cands"]])]
        trace.update(x1=x1, stage1=s1)
        if time.perf_counter() - t_start > limit:                           # Out of time before the matcher: decline rather than answer late.
            trace["reason"] = "time budget before X3"
            return self._decide(m, False, None, 0.0, None, None, b_req, b_sent, t_start, limit, trace, None)

        # X3 (x3_rerank loop body) on the frame CFOG used, as 8-bit.
        ts = time.perf_counter()
        x3c = c["x3"]
        q8 = (np.clip(grey_m, 0, 1) * 255 + 0.5).astype("uint8")
        k_w = min(1.0, x3c["work_max"] / max(q8.shape))
        if k_w != 1.0:
            wd, ht = round(q8.shape[1] * k_w), round(q8.shape[0] * k_w)
            qx = cv2.resize(q8, (wd, ht), interpolation=cv2.INTER_AREA)
            mx = cv2.resize(mask.astype(np.uint8), (wd, ht), interpolation=cv2.INTER_NEAREST) > 0
            g = bg * q8.shape[1] / wd
        else:
            qx, mx, g = q8, mask, bg
        sw, sh = round(qx.shape[1] * x3c["crop_scale"]), round(qx.shape[0] * x3c["crop_scale"])
        valid_fits, reasons, cand_log = [], [], []
        x3_list = s1[:x3c["n_cands"]]
        es = int(self.f2["x3_early_stop_inliers"] or 0)
        xc = self.f2.get("x3_conf") or {}
        conf_on = bool(xc.get("on")) and self.f2["answer"] == "x3_valid"         # settings() keeps it off when the confidence is off.
        box = lambda cd: (cd["centre_e"] - sw * g / 2, cd["centre_n"] - sh * g / 2, cd["centre_e"] + sw * g / 2, cd["centre_n"] + sh * g / 2)  # noqa: E731
        pool = self.rr._pool if _opt("X3") else None
        futs = None
        if pool is not None:                                                # The pool reads map windows while the GPU matches.
            futs = [pool.submit(lambda b=box(cd): C.read_box(C._thread_srcs(self.srcs), *b, sw, sh)) for cd in x3_list]
        for kk, cd in enumerate(x3_list):
            if time.perf_counter() - t_start > limit:
                if futs is not None:
                    for f_ in futs:
                        f_.cancel()
                trace["reason"] = "time budget inside X3"
                return self._decide(m, False, None, 0.0, None, None, b_req, b_sent, t_start, limit, trace, None)
            ce, cn = cd["centre_e"], cd["centre_n"]
            if futs is not None:
                grey_s, _cov = futs[kk].result()
            else:
                grey_s, _cov = C.read_box(self.srcs, *box(cd), sw, sh)
            s = np.zeros((sh, sw, 3), np.uint8) if grey_s is None else cv2.cvtColor((grey_s * 255 + 0.5).astype(np.uint8), cv2.COLOR_GRAY2RGB)
            res = self.matcher.match(qx, s, mx)
            pq = np.asarray(res["pts_q"], np.float64).reshape(-1, 2)
            ps = np.asarray(res["pts_s"], np.float64).reshape(-1, 2)
            fit = _fit_similarity(pq, ps, mx, qx.shape, s.shape, x3c)
            ent = dict(rank=kk, inl=int(fit.get("inliers", 0)), matches=int(fit.get("matches", 0)), valid="centre_px" in fit)
            cand_log.append(ent)
            if "centre_px" in fit:
                we, wn = _to_world(fit["centre_px"][0], fit["centre_px"][1], ce, cn, g, sw, sh)
                valid_fits.append(dict(rank=kk, inliers=fit["inliers"], matches=fit["matches"], e=we - off_e, n=wn - off_n,
                                       _inl=fit["_inl"], _crop=(ce, cn, sw, sh)))
                ent.update(e=round(we - off_e, 2), n=round(wn - off_n, 2))
                if es and fit["inliers"] >= es:                             # F'': the first valid fit with enough inliers ends X3.
                    if futs is not None and not conf_on:
                        for f_ in futs[kk + 1:]:
                            f_.cancel()
                    break
            else:
                reasons.append(fit["reason"])
        n_main = len(cand_log)
        if conf_on and n_main < len(x3_list):
            # 2.2.0 (x3_rerank GEOLOC_X3_CONF): after an early stop the remaining candidates are matched for the confidence only
            # (never as a winner): their inlier counts are this frame's own wrong-place null. They are skipped once less than
            # reserve_s is left, so they never cost an answer (X4, B's reply and E0 still fit within the per-frame limit).
            tc = time.perf_counter()
            for kk in range(n_main, len(x3_list)):
                if time.perf_counter() - t_start > limit - float(xc.get("reserve_s", 3.0)):
                    trace["x3_conf_cut"] = len(x3_list) - kk
                    break
                cd = x3_list[kk]
                ce, cn = cd["centre_e"], cd["centre_n"]
                grey_s, _cov = futs[kk].result() if futs is not None else C.read_box(self.srcs, *box(cd), sw, sh)
                s = np.zeros((sh, sw, 3), np.uint8) if grey_s is None else cv2.cvtColor((grey_s * 255 + 0.5).astype(np.uint8), cv2.COLOR_GRAY2RGB)
                res = self.matcher.match(qx, s, mx)
                pq = np.asarray(res["pts_q"], np.float64).reshape(-1, 2)
                ps = np.asarray(res["pts_s"], np.float64).reshape(-1, 2)
                fit = _fit_similarity(pq, ps, mx, qx.shape, s.shape, x3c)
                ent = dict(rank=kk, confonly=True, inl=int(fit.get("inliers", 0)), matches=int(fit.get("matches", 0)), valid="centre_px" in fit)
                if "centre_px" in fit:
                    we, wn = _to_world(fit["centre_px"][0], fit["centre_px"][1], ce, cn, g, sw, sh)
                    ent.update(e=round(we - off_e, 2), n=round(wn - off_n, 2))
                cand_log.append(ent)
            if futs is not None:
                for f_ in futs[len(cand_log):]:
                    f_.cancel()
            trace["seconds"]["x3_conf"] = time.perf_counter() - tc
        conf_places = F2.x3_conf_places(cand_log, m["alt"], m["cam_fx"]) if self.f2["confidence"]["on"] else None
        trace.update(x3_cand_log=cand_log, x3_conf_places=conf_places)
        valid_fits.sort(key=lambda d: -d["inliers"])
        if valid_fits:
            win = valid_fits[0]
            drone_e, drone_n = win["e"], win["n"]
            x3 = dict(winner_src="x3", winner_src_rank=win["rank"], x3_valid=True, x3_inliers=win["inliers"],
                      x3_inlier_ratio=win["inliers"] / max(win["matches"], 1), x3_agree_cfog1=win["rank"] == 0,
                      x3_runner_ratio=valid_fits[1]["inliers"] / win["inliers"] if len(valid_fits) > 1 else 0.0)
        else:
            c0 = s1[0]
            drone_e, drone_n = c0["centre_e"] - off_e, c0["centre_n"] - off_n
            x3 = dict(winner_src=x1["winner_src"], winner_src_rank=0, x3_valid=False, x3_inliers=0, x3_inlier_ratio=0.0,
                      x3_agree_cfog1=True, x3_runner_ratio=0.0)
        trace["seconds"]["x3"] = time.perf_counter() - ts
        trace.update(x3=x3, drone_en=(drone_e, drone_n), x3_reasons=reasons)

        # Answer rule, then conversion to WGS84.
        if self.f2["answer"] == "x3_valid":
            # F'': D answers iff X3 found a valid geometric fit; its position is X4's when the BIC test accepts it, else X3's;
            # then E0 with B's back-end (no B reply: D alone).
            ok_d, p = bool(x3["x3_valid"]), float(x3["x3_inlier_ratio"])
            if ok_d and self.f2["x4"]["on"]:
                ts = time.perf_counter()
                win = valid_fits[0]
                try:
                    e4, n4, x4 = F2.x4_bic(win["_inl"][0], win["_inl"][1], g, qx.shape[1], qx.shape[0], win["_crop"], (off_e, off_n),
                                           m["alt"], (drone_e, drone_n), self.f2["x4"])
                except Exception as e:  # noqa: BLE001  (an X4 failure keeps X3's position, never loses the answer)
                    _log(f"X4 failed ({type(e).__name__}: {e}); X3 position kept")
                    e4, n4, x4 = drone_e, drone_n, dict(x4_accepted=0, x4_error=f"{type(e).__name__}: {e}")
                drone_e, drone_n = e4, n4
                trace["x4"] = x4
                trace["seconds"]["x4"] = time.perf_counter() - ts
            return self._decide(m, ok_d, (drone_e, drone_n), p, x3, conf_places, b_req, b_sent, t_start, limit, trace, image_path)
        sig = Rule.signals(x1, x3, S.texture(image_path))
        ok, p = self.rule.answer(sig)
        trace.update(signals=sig, prob=p, answered=bool(ok))
        trace["seconds"]["total"] = time.perf_counter() - t_start
        if not ok:
            return None
        lat, lon = S.to_wgs84(drone_e, drone_n, self.crs)
        return Fix(lat, lon, p)

    def _decide(self, m, ok_d, d_en, p, x3, places, b_req, b_sent, t_start, limit, trace, image_path):
        """Combine D's answer (X3 valid fit; X4 position) with B's reply by E0 (F''); sigma is the scoring tolerance.
        Confidence (2.2.0, f2_combine.py; only with f2.json confidence.on, off by default since 2.2.1): a-contrario posterior of the
        answer's place over D's verified places (`places`, from F2.x3_conf_places; None when D stopped before X3) and B's checked
        place. With the confidence off: X3's inlier ratio for D's answers, 0.5 for B alone."""
        rep = self._b_collect(b_req, b_sent, t_start, limit, trace)
        sigma = math.hypot(8.0, 3.0 * max(float(m["alt"]), 100.0) / float(m["cam_fx"]))
        src, en = F2.e0(ok_d, d_en, rep, sigma)
        ok = en is not None
        if ok and self.f2["confidence"]["on"]:
            p = F2.answer_confidence(en, places, rep, sigma)
        elif ok and src == "B":
            p = 0.5
        trace.update(e0=src, prob=p, answered=ok, sigma_m=sigma)
        if not ok:
            trace.setdefault("reason", f"e0 {src}")
        trace["seconds"]["total"] = time.perf_counter() - t_start
        if not ok:
            return None
        lat, lon = S.to_wgs84(en[0], en[1], self.crs)
        return Fix(lat, lon, p)
