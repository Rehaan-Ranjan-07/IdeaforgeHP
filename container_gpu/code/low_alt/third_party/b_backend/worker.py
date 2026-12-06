"""B's half of F'' as a persistent worker process (low_alt 2.1.0). Run by low_alt/b_client.py, never imported.

Why a process: B's packages are called `pipeline`, `ppt`, `prep`, `geoloc`, `tirpp` (B's own versions), the same names low_alt's vendored
code puts on sys.path. A separate interpreter with only B's folders on its path keeps both unchanged, as in the source's three environments.

Protocol on stdin/stdout, binary: 4-byte big-endian length + pickle. The first message out is {"ready": True} (or {"error": ...}); then one
reply per request. Everything B prints goes to stderr. Request = D's per-frame products (the same arrays the source passes in files):
  alt, cam_fx; grey_match (uint8, D's match frame), mask, gsd_m, offset_e_m, offset_n_m, footprint_m;
  search_e, search_n (start + offset, map CRS); q = {"d1": (2, dim) [query, inverted], "configa": (2, dim)}; budget_s (cap on B's budget)
Reply = {status ok|no_match|error, est_e, est_n, est_lat, est_lon, reason, stop, n_places, n_checked, sig_blocks, thr, t_* ...}.

The code below is p4_shortlist.py (the shared top-50 shortlist: B's whitened indexes, neighbour smoothing, average of the two models' cosines,
NMS 0.5 x tile) followed by p4_b_backend.py + p4_b_backend_opt.py (cheap CFOG order, merge, whole-frame checks, block test, budget counted from
the start of the back-end; no retrieval embedders loaded, the map window of a check reused by its block test), with the source's constants.
Only changes: frames come in memory instead of npz files; UavPrep is not built (the back-end never preprocesses); the budget can be capped.
"""
import io
import json
import math
import os
import pickle
import struct
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
BROOT = os.path.join(HERE, "samf_cfog")
sys.path.insert(0, BROOT)
sys.path.insert(0, os.path.join(HERE, "stubs"))
OUT = os.fdopen(os.dup(1), "wb", buffering=0)          # the protocol channel; B's prints must not reach it
sys.stdout = sys.stderr

import numpy as np  # noqa: E402

K = 50


def send(obj):
    b = pickle.dumps(obj, protocol=4)
    OUT.write(struct.pack(">I", len(b)) + b)


def recv():
    h = sys.stdin.buffer.read(4)
    if len(h) < 4:
        return None
    n = struct.unpack(">I", h)[0]
    buf = io.BytesIO()
    while buf.tell() < n:
        chunk = sys.stdin.buffer.read(n - buf.tell())
        if not chunk:
            return None
        buf.write(chunk)
    return pickle.loads(buf.getvalue())


def build(cfg_path, maps):
    from dataclasses import replace
    import pipeline.locate as _loc
    if not hasattr(_loc, "rrf"):
        def rrf(*a, **k):
            raise NotImplementedError("rrf missing in shipped B code")
        _loc.rrf = rrf
    from pipeline.embedders import INPUT_PX
    from pipeline.fusion import fuse_scores, hits_from_scores
    from pipeline.locate import Index, Locator, a_import, b_import, PrepConfig, SatMap
    from pipeline.settings import PipeConfig
    import torch

    pc = PipeConfig.load(cfg_path)
    t0 = time.perf_counter()

    class BackendLocator(Locator):                       # p4_b_backend_opt.BackendLocator (OPT 12) without UavPrep
        def __init__(self, map_paths, pc_):
            import rasterio
            self.pc = pc_
            self.cfg = PrepConfig(out_px=pc_.input_px, vignetting=pc_.vignetting, vignette_file=pc_.vignette_file, use_dem=False,
                                  prep_mode=pc_.prep_mode, restormer_ckpt=pc_.restormer_ckpt, wallis=pc_.wallis,
                                  final_prep=pc_.final_prep, dem_path=pc_.final_dem)
            b_import(self.cfg)
            a_import(pc_)
            from geoloc import cfog as A_cfog, multicrop
            self.A_cfog, self.multicrop = A_cfog, multicrop
            self.map_paths = list(map_paths)
            self.smap = SatMap(self.map_paths)
            self.prep = None
            self.retr, self.model, self.index = [], None, None
            self.rr = A_cfog.Reranker([rasterio.open(p) for p in self.map_paths], margin=pc_.cfog_margin, scale=pc_.cfog_scale,
                                      device="cuda" if torch.cuda.is_available() else "cpu")
            from ppt.area import features
            self._feat3 = features
            from pyproj import Transformer
            self.to_ll = Transformer.from_crs(self.smap.crs, "EPSG:4326", always_xy=True)
            self._last = None

        def _check(self, fr, de, dn):
            win = {}
            orig = self._window

            def keep(de_, dn_, n_, g_):
                win["w"] = orig(de_, dn_, n_, g_)
                return win["w"]
            self._window = keep
            try:
                c = super()._check(fr, de, dn)
            finally:
                del self._window
            if self._last is not None:
                self._last.pop("_win", None)
            if c is not None and "w" in win:
                c["_win"] = win["w"]
                self._last = c
            return c

        def _block_sig(self, fr, c, tol_m):
            if "blk" in c or "_win" not in c:
                return super()._block_sig(fr, c, tol_m)
            w = c.pop("_win")
            self._window = lambda *_a: w
            try:
                return super()._block_sig(fr, c, tol_m)
            finally:
                del self._window

    loc = BackendLocator(maps, pc)
    idirs = dict(d1=pc.index_dir, configa=pc.index_configa)
    names = list(pc.retrieval_models)
    from circle_index import make_index                  # low_alt 2.5.0: per-frame circle reads when the export exists
    idx = {nm: make_index(idirs[nm], replace(pc, embedder=nm, input_px=INPUT_PX[nm], index_dir=idirs[nm])) for nm in names}
    print(f"[b_worker] ready in {time.perf_counter() - t0:.0f} s: {len(maps)} map file(s), indexes {names}", flush=True)
    return pc, loc, idx, names, fuse_scores, hits_from_scores


def handle(req, pc, loc, idx, names, fuse_scores, hits_from_scores):
    from ppt.scoring import ps_sigma
    from pipeline.locate import search_lists
    rec = dict(status="no_match")
    t_in = time.perf_counter()
    first = idx[names[0]]
    sizes = sorted(first.sizes())
    foot = float(req["footprint_m"])
    L = min(sizes, key=lambda s: abs(np.log(s / foot)))                        # D's own level rule (nearest footprint, log scale)
    parts = [idx[nm].score_all(L, np.asarray(req["q"][nm], np.float32), req["search_e"], req["search_n"], pc.radius_m) for nm in names]
    xy, s = fuse_scores(parts, first.step_frac * L, pc.fusion)
    hs = hits_from_scores(xy, s, L, K, pc.nms_frac)
    rec["level_m"] = L
    rec["t_search"] = time.perf_counter() - t_in
    t0 = time.perf_counter()                                                   # the back-end's own clock (its budget starts here)
    budget = min(float(pc.time_budget_s), float(req.get("budget_s", math.inf)))
    gm = np.asarray(req["grey_match"], np.float32) / 255.0
    m = np.asarray(req["mask"], bool)
    g = float(req["gsd_m"])
    oe, on = float(req["offset_e_m"]), float(req["offset_n_m"])
    H, W = m.shape
    uav = np.array([(W - 1) / 2 - oe / g, (H - 1) / 2 + on / g])
    cands = [dict(centre_e=h["centre_e"], centre_n=h["centre_n"], score=h["score"], tile_side=L, cid=k, src="p4", src_rank=k)
             for k, h in enumerate(hs)]
    if cands:
        ranked = loc.rr(cands, gm, w_desc=0.5, q_mask=m, q_gsd=g)
        by_id = {d["cid"]: d.get("peak", -1.0) for d in ranked}
        for d in cands:
            d["peak"] = float(by_id.get(d["cid"], -1.0))
        cands.sort(key=lambda d: -d["peak"])
    places = []
    for d in cands:
        if all(math.hypot(d["centre_e"] - o["centre_e"], d["centre_n"] - o["centre_n"]) > pc.merge_frac * L for o in places):
            places.append(d)
    places = places[:pc.max_checks]
    rec["t_order"] = time.perf_counter() - t0
    qv = np.where(m, gm * 255.0 + 1.0, 0.0).astype(np.float32)
    rots, scs = search_lists(loc._reach_px(m, uav), pc.check_rot_range, pc.check_scale_range, pc.check_tol_px)
    ext = max(uav[0], W - 1 - uav[0], uav[1], H - 1 - uav[1]) * g * max(scs)
    fr = dict(q=qv, qm=m, uav=uav, g=g, n=int(round(2 * (ext + pc.check_margin_frac * L) / g)), rots=rots, scs=scs)
    sig = float(ps_sigma(req["alt"], req["cam_fx"]))
    tol_m = max(sig, g)
    thr = math.log10(max(len(places), 1) / pc.derived_eps)
    checked, stop = [], "all"
    for k, d in enumerate(places):
        if time.perf_counter() - t0 > budget:
            stop = f"time after {k}"
            break
        c = loc._check(fr, d["centre_e"] - oe, d["centre_n"] - on)
        if c is None:
            continue
        checked.append(c)
        b = max(checked, key=lambda x: x["score"])
        if loc._block_sig(fr, b, tol_m)["sig"] >= thr:
            stop = f"blocks after {k + 1}"
            break
    rec.update(n_places=len(places), n_checked=len(checked), stop=stop, thr=thr, budget_s=budget)
    if checked:
        best = max(checked, key=lambda x: x["score"])
        bk = loc._block_sig(fr, best, tol_m)
        lon, lat = loc.to_ll.transform(best["e"], best["n"])
        ok = bk["sig"] >= thr
        rec.update(est_e=best["e"], est_n=best["n"], est_lat=lat, est_lon=lon, score=best["score"], sig_blocks=float(bk["sig"]),
                   status="ok" if ok else "no_match", reason="" if ok else "blocks")
    else:
        rec["reason"] = "no candidate"
    rec["total_s"] = time.perf_counter() - t0
    return rec


def main():
    cfg_path, maps = sys.argv[1], sys.argv[2].split(",")
    try:
        state = build(cfg_path, maps)
    except Exception as e:  # noqa: BLE001
        send(dict(error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()))
        return 1
    send(dict(ready=True))
    while True:
        req = recv()
        if req is None or req.get("quit"):
            return 0
        try:
            rep = handle(req, *state)
        except Exception as e:  # noqa: BLE001
            rep = dict(status="error", reason=f"{type(e).__name__}: {e}", trace=traceback.format_exc(limit=4))
        send(rep)
        if os.environ.get("GEOLOC_EMPTY_CACHE", "1") != "0":                   # hand back cached GPU blocks after each frame (shared 16 GB)
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    sys.exit(main())
