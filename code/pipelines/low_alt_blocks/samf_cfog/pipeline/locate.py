"""One frame -> lat/lon or no match.  Retrieval finds the places, a whole-frame CFOG check places the frame, a block-evidence test decides.

  prep        prep.uav: the frame flattened to its own ground pixel (h / fx), north-up, and the query square of the largest tile size that fits
  search      each retrieval model (D1, Config A) scores its own whitened tile index of that size inside the 5 km circle (9 query copies,
              neighbour smoothing); the models' scores are averaged; NMS -> max_checks places
  vote        A's multi-crop vote (tile sizes >= 320 m): sub-squares level_gap sizes down, each searched, hits shifted back
  order       A's cheap CFOG pass orders the places (it drops none); the first max_checks are kept (pool_mult x the search size before the cut)
  check       for every place, in that order: the WHOLE flattened frame against a map window at the frame's own ground pixel (footprint +
              check_margin_frac x tile), B's match_dense over headings +-check_rot_range x scales 1 +- check_scale_range (steps derived per frame)
  evidence    after every check, the best place so far (highest CFOG score) gets the block test (ppt.dense.block_agreement): the frame in
              block_grid x block_grid blocks, each matched over the whole window, agreeing within the scoring sigma of the whole-frame shift;
              sig = -log10 P(that many agree by luck). Answer and stop when sig >= log10(places / eps), eps = 1/3 (+10 right against -20 wrong)
  answer      the CFOG position of that place as found; at the time budget or after all places: the best place if it passes, else no match

No matcher, no pose refinement, no score threshold. Truth is never read here.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from pipelines.low_alt_blocks.samf_cfog.prep.config import PrepConfig, b_import
from pipelines.low_alt_blocks.samf_cfog.prep.tiles import SatMap, to_map_xy
from pipelines.low_alt_blocks.samf_cfog.prep.uav import UavPrep, _crop, _mask_px, _to_px, stretch

from .settings import PipeConfig, a_import, search_lists


def nms(xy, radius, k):
    keep = []
    for i in range(len(xy)):
        if all(math.hypot(*(xy[i] - xy[j])) > radius for j in keep):
            keep.append(i)
            if len(keep) == k:
                break
    return keep


def smooth(s, xy, step):
    """Tile scores on the tile grid: 0.5 x own score + 0.5 x mean of the (up to 8) grid neighbours' scores.
    The true place is covered by several overlapping tiles that all score well; a look-alike is often one spike."""
    k = np.round(xy / step).astype(np.int64)
    k -= k.min(0)
    G = np.full((k[:, 1].max() + 3, k[:, 0].max() + 3), np.nan, np.float32)
    G[k[:, 1] + 1, k[:, 0] + 1] = s
    tot, cnt = np.zeros_like(G), np.zeros_like(G)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx or dy:
                v = np.roll(np.roll(G, dy, 0), dx, 1)
                ok = np.isfinite(v)
                tot[ok] += v[ok]
                cnt[ok] += 1
    nb = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)[k[:, 1] + 1, k[:, 0] + 1]
    return np.where(np.isfinite(nb), 0.5 * s + 0.5 * nb, s)


class Index:
    """Stored tile embeddings, one array per size (float16 on disk, float32 per search).
    With pc.whiten_dim > 0 every size is whitened right after loading (PCA learned from that size's map tiles,
    cached in an .npz): tiles are stored as whiten_dim-d, and search() projects the queries the same way."""

    def __init__(self, index_dir, pc: PipeConfig | None = None):
        self.dir = Path(index_dir)
        self.pc = pc
        self.wt = {}
        if (self.dir / "whitened.json").exists():              # a ready whitened index (pipeline.export_whitened)
            self._load_whitened()
            return
        self.man = json.loads((self.dir / "manifest.json").read_text())
        self.levels = {}
        import torch
        # on CUDA the embeddings live on the GPU (fp16, ~1.6 GB for ~99k tiles): the search is a GPU matmul instead
        # of a CPU float32 copy + matmul (~0.9 s per search on Colab's CPU)
        self.dev = "cuda" if torch.cuda.is_available() else None
        from .build_index import grid_keys, size_files
        step_frac = self.man.get("settings", self.man).get("step", 0.4)
        self.step_frac = step_frac
        t0, n_all = time.time(), 0
        for L in self.man["sizes"]:
            # base file + extension shards; for a tile position present twice the later file wins.
            # Positions first (small), then one output array filled file by file: no temporary full-size copies.
            files = size_files(self.dir, L)
            xy_parts = [np.load(f)["xy"] for f in files]
            keys = [grid_keys(xy, step_frac * L) for xy in xy_parts]
            last = {}
            for pi, k in enumerate(keys):
                last.update(zip(k.tolist(), [pi] * len(k)))
            keeps = [np.array([last[x] == pi for x in k.tolist()], bool) for pi, k in enumerate(keys)]
            n = int(sum(kp.sum() for kp in keeps))
            dim = int(self.man.get("dim", 8192))
            emb = torch.empty((n, dim), dtype=torch.float16, device=self.dev) if self.dev else np.empty((n, dim), np.float16)
            i = 0
            for f, kp in zip(files, keeps):
                e = np.load(f)["emb"][kp]
                emb[i:i + len(e)] = torch.from_numpy(e).to(self.dev) if self.dev else e
                i += len(e)
                del e
            self.levels[float(L)] = (emb, np.concatenate([xy[kp] for xy, kp in zip(xy_parts, keeps)]) if n else np.zeros((0, 2)))
            n_all += n
        print(f"index: {n_all} tiles in {len(self.levels)} sizes loaded in {time.time() - t0:.0f} s"
              + (f" ({torch.cuda.memory_allocated() / 1e9:.1f} GB on the GPU)" if self.dev else ""), flush=True)
        if pc is not None and pc.whiten_dim:
            self._whiten(pc)

    def _load_whitened(self):
        """Load an index exported by pipeline.export_whitened: per size the whitened (1024-d, fp16) tile embeddings and
        positions, plus each size's mean and projection. Nothing raw (8192-d) is ever loaded, nothing is learned."""
        import torch
        j = json.loads((self.dir / "whitened.json").read_text())
        self.man, self.step_frac, self.levels = j["manifest"], j["step"], {}
        self.dev = "cuda" if torch.cuda.is_available() else None
        dev = self.dev or "cpu"
        wz = np.load(self.dir / "whiten.npz")
        t0, n_all = time.time(), 0
        for L in j["sizes"]:
            z = np.load(self.dir / f"W{L:g}.npz")
            emb = torch.from_numpy(z["emb"]).to(dev) if self.dev else z["emb"]
            self.levels[float(L)] = (emb, z["xy"])
            self.wt[float(L)] = (torch.from_numpy(wz[f"mu_{L:g}"].astype(np.float32)).to(dev),
                                 torch.from_numpy(wz[f"W_{L:g}"].astype(np.float32)).to(dev))
            n_all += len(z["xy"])
        print(f"index (whitened, {j['dim']}-d): {n_all} tiles in {len(self.levels)} sizes loaded in "
              f"{time.time() - t0:.0f} s" + (f" ({torch.cuda.memory_allocated() / 1e9:.1f} GB on the GPU)" if self.dev else ""),
              flush=True)

    # ---------------------------------------------------------------- whitening (map tiles only)
    def _whiten(self, pc):
        import torch
        D = int(pc.whiten_dim)
        cache = Path(pc.whiten_cache) if pc.whiten_cache else self.dir / f"whiten_d{D}.npz"
        have = dict(np.load(cache)) if cache.exists() else {}
        t0, new = time.time(), {}
        dev = self.dev or "cpu"
        for L in list(self.levels):
            emb, xy = self.levels[L]
            E = emb if isinstance(emb, torch.Tensor) else torch.from_numpy(emb)
            key = f"{L:g}"
            if f"mu_{key}" in have and have[f"W_{key}"].shape[1] <= D:
                mu = torch.from_numpy(have[f"mu_{key}"].astype(np.float32)).to(dev)
                W = torch.from_numpy(have[f"W_{key}"].astype(np.float32)).to(dev)
            else:
                mu, W = self._learn(E, pc.whiten_sample, D, dev)
                new[f"mu_{key}"] = mu.cpu().numpy()
                new[f"W_{key}"] = W.cpu().numpy().astype(np.float16)
            P = torch.empty((E.shape[0], W.shape[1]), dtype=torch.float16 if self.dev else torch.float32, device=dev)
            for i in range(0, E.shape[0], 16384):
                x = (E[i:i + 16384].to(dev).float() - mu) @ W
                P[i:i + 16384] = (x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)).to(P.dtype)
            self.levels[L] = (P if self.dev else P.numpy().astype(np.float16), xy)
            self.wt[L] = (mu, W)
            del emb, E
            if self.dev:
                torch.cuda.empty_cache()
        if new:
            try:
                np.savez(cache, **have, **new)
                print(f"whitening learned for {len(new) // 2} sizes, saved to {cache}", flush=True)
            except OSError as e:
                print(f"whitening not cached ({e})", flush=True)
        print(f"index whitened to {D} dims in {time.time() - t0:.0f} s"
              + (f" ({torch.cuda.memory_allocated() / 1e9:.1f} GB on the GPU)" if self.dev else ""), flush=True)

    @staticmethod
    def _learn(E, n_sample, D, dev):
        """Mean + PCA whitening (top D directions) of one size's tile embeddings (a random sample)."""
        import torch
        n = E.shape[0]
        mu = torch.zeros(E.shape[1], dtype=torch.float32, device=dev)
        for i in range(0, n, 16384):
            mu += E[i:i + 16384].to(dev).float().sum(0)
        mu /= n
        sel = torch.randperm(n, generator=torch.Generator().manual_seed(0))[:n_sample]
        if len(sel) < E.shape[1]:
            X = E[sel.to(E.device)].to(dev).float() - mu
            _, sv, Vh = torch.linalg.svd(X, full_matrices=False)
            lam, V = sv ** 2 / len(sel), Vh.T
        else:
            C = torch.zeros((E.shape[1], E.shape[1]), dtype=torch.float32, device=dev)
            for i in range(0, len(sel), 4096):
                X = E[sel[i:i + 4096].to(E.device)].to(dev).float() - mu
                C += X.T @ X
            lam, V = torch.linalg.eigh(C / len(sel))
            lam, V = lam.flip(0), V.flip(1)
        D = int(min(D, len(sel) - 1))
        return mu, V[:, :D] / torch.sqrt(lam[:D].clamp_min(0) + 1e-6 * lam[0])

    def project(self, L, qembs):
        """Raw 8192-d query embeddings -> the index's space for size L (identity when not whitened)."""
        q = np.asarray(qembs, np.float32)
        if float(L) not in self.wt:
            return q
        import torch
        mu, W = self.wt[float(L)]
        x = (torch.from_numpy(q).to(mu.device) - mu) @ W
        return (x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)).cpu().numpy()

    def sizes(self):
        return sorted(self.levels)

    def _scores(self, emb, sel, qembs):
        q = np.asarray(qembs, np.float32)
        if self.dev:
            import torch
            idx = torch.from_numpy(sel).to(self.dev)
            qt = torch.from_numpy(q).to(self.dev, torch.float16)
            return (emb.index_select(0, idx) @ qt.T).float().max(1).values.cpu().numpy()
        return (emb[sel].astype(np.float32) @ q.T).max(1)

    def score_all(self, L, qembs, cx, cy, radius):
        """Every tile of size L within radius (+ L/2) of (cx, cy): (tile centres, their scores): the best query copy's cosine in the
        index's (whitened) space, then neighbour smoothing if pc.smooth. search() takes the best of these after thinning; the
        retrieval comparison fuses several models' scores before thinning."""
        emb, xy = self.levels[float(L)]
        sel = np.nonzero(np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) <= radius + L / 2)[0]
        if not len(sel):
            return np.zeros((0, 2)), np.zeros(0, np.float32)
        s = self._scores(emb, sel, self.project(L, qembs))
        if self.pc is not None and self.pc.smooth and len(sel) > 1:
            s = smooth(s, xy[sel], self.step_frac * L)
        return xy[sel], s

    def search(self, L, qembs, cx, cy, radius, k, nms_frac):
        emb, xy = self.levels[float(L)]
        sel = np.nonzero(np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) <= radius + L / 2)[0]
        if not len(sel):
            return []
        q = self.project(L, qembs)
        s = self._scores(emb, sel, q)                                     # best over query copies
        if self.pc is not None and self.pc.smooth and len(sel) > 1:
            s = smooth(s, xy[sel], self.step_frac * L)
        order = np.argsort(-s)[:max(20 * k, 200)]
        keep = nms(xy[sel[order]], nms_frac * L, k)
        return [dict(centre_e=float(xy[sel[order[j]], 0]), centre_n=float(xy[sel[order[j]], 1]),
                     score=float(s[order[j]]), tile_side=float(L)) for j in keep]


class Locator:
    def __init__(self, map_paths, pc: PipeConfig = PipeConfig(), prep_cfg: PrepConfig | None = None, model=None):
        import rasterio
        self.pc = pc
        self.cfg = prep_cfg or PrepConfig(out_px=pc.input_px, vignetting=pc.vignetting, vignette_file=pc.vignette_file,
                                          use_dem=False, prep_mode=pc.prep_mode, restormer_ckpt=pc.restormer_ckpt,
                                          wallis=pc.wallis)
        b_import(self.cfg)
        a_import(pc)
        from pipelines.low_alt_blocks.samf_cfog.geoloc import cfog as A_cfog, multicrop
        self.A_cfog, self.multicrop = A_cfog, multicrop
        self.map_paths = [map_paths] if isinstance(map_paths, str) else list(map_paths)
        self.smap = SatMap(self.map_paths)
        self.prep = UavPrep(self.cfg, self.smap.crs)
        # retrieval models: [(name, embedder, index)]. () in pc.retrieval_models = the single model pc.embedder (D1 by default, as always)
        from .embedders import INPUT_PX, make_embedder
        names = list(pc.retrieval_models) or [pc.embedder]
        idirs = dict(d1=pc.index_dir, configa=pc.index_configa, swin=pc.index_swin)
        self.retr = []
        for i, name in enumerate(names):
            if len(names) == 1 and name == pc.embedder == "d1":
                pcm = pc
            else:
                pcm = replace(pc, embedder=name, input_px=INPUT_PX[name], index_dir=idirs[name])
            idx = Index(pcm.index_dir, pcm)
            emb = model if (model is not None and i == 0) else make_embedder(pcm)
            self.retr.append((name, emb, idx))
        self.model, self.index = self.retr[0][1], self.retr[0][2]       # the primary model
        import torch
        self.rr = A_cfog.Reranker([rasterio.open(p) for p in self.map_paths], margin=pc.cfog_margin,
                                  scale=pc.cfog_scale, device="cuda" if torch.cuda.is_available() else "cpu")
        # B's CFOG features: ppt.area.features runs on the GPU with CUDA (B: identical output to ppt.dense.cfog) and
        # falls back to the CPU version otherwise; match_dense only uses it when passed as feat=
        from pipelines.low_alt_blocks.samf_cfog.ppt.area import features
        self._feat3 = features
        from pyproj import Transformer
        self.to_ll = Transformer.from_crs(self.smap.crs, "EPSG:4326", always_xy=True)

    # ---------------------------------------------------------------------------------------------------------
    def _square(self, flat, cpx, side, n):
        q, qm, _ = flat
        cq = _crop(q.astype(np.float32), cpx, side)
        cm = _crop(qm.astype(np.uint8), cpx, side) > 0
        return _to_px(cq, cm, n, self.cfg.stretch_pct), _mask_px(cm, n)

    def _copies(self, p, side=None, n=None):
        """252 px query copies: heading x size about the crop centre (rot 0 / size 1 = the plain query).
        side = the square's side in frame pixels (default: the query's own tile size; the multi-scale variant passes the next size)."""
        import cv2
        q, qm, _ = p["_flat"]
        cpx, pc = p["_cpx"], self.pc
        side = side or p["crop_px"]
        q32, m8 = q.astype(np.float32), qm.astype(np.uint8)
        ims = []
        for rot in pc.query_rots:
            for sc in pc.query_scales:
                if rot == 0 and sc == 1:
                    qq, mm = q32, m8
                else:
                    A = cv2.getRotationMatrix2D((float(cpx[0]), float(cpx[1])), rot, sc)
                    qq = cv2.warpAffine(q32, A, (q.shape[1], q.shape[0]), flags=cv2.INTER_LINEAR)
                    mm = cv2.warpAffine(m8, A, (q.shape[1], q.shape[0]), flags=cv2.INTER_NEAREST)
                ims.append(_to_px(_crop(qq, cpx, side), _crop(mm, cpx, side) > 0, n or self.cfg.out_px, self.cfg.stretch_pct))
        return ims

    @property
    def feat(self):
        """CFOG feature function of the checks: B's 3 x 3 Sobel version (ppt.area.features: the GPU twin of ppt.dense.cfog)."""
        return self._feat3

    def _embed_all(self, make_ims):
        """{model name: query embeddings}; make_ims(n) = the query images at the model's input size n."""
        return {name: emb.queries(make_ims(emb.input_px)) for name, emb, _ in self.retr}

    def _search(self, L, qes, cx, cy, k):
        """Top-k places of size L around (cx, cy): one model's index search, or, with several models, the tile scores
        fused at score level (pc.fusion) and then thinned."""
        pc = self.pc
        if len(self.retr) == 1:
            name, _, idx = self.retr[0]
            return idx.search(L, qes[name], cx, cy, pc.radius_m, k, pc.nms_frac)
        from .fusion import fuse_scores, hits_from_scores
        parts = [idx.score_all(L, qes[name], cx, cy, pc.radius_m) for name, _, idx in self.retr]
        xy, s = fuse_scores(parts, self.index.step_frac * L, pc.fusion)
        return hits_from_scores(xy, s, L, k, pc.nms_frac)

    def _vote(self, p, sq, prior):
        pc, sizes = self.pc, self.index.sizes()
        L = p["size_m"]
        k = sizes.index(L)
        if not pc.vote or k - pc.level_gap < 0:
            return [], 0
        L2 = sizes[k - pc.level_gap]
        if any(L2 not in idx.levels for _, _, idx in self.retr):     # a model without this size: no vote
            return [], 0
        flat, cpx, g = p["_flat"], p["_cpx"], p["gsd"]
        specs, offs = [], []
        for oe, on in self.multicrop.crop_grid(L, L, L2)[:pc.vote_max_crops]:
            c = cpx + np.round([oe / g, -on / g])
            s = int(round(L2 / g))
            if _crop(flat[1].astype(np.uint8), c, s).mean() < pc.vote_min_valid:
                continue
            specs.append((c, s))
            offs.append((oe, on))
        if not specs:
            return [], 0
        E = {name: emb.queries([self._square(flat, c, s, emb.input_px)[0] for c, s in specs]) for name, emb, _ in self.retr}
        k_v, k_o = int(round(pc.k_vote * pc.pool_mult)), int(round(pc.k_sq * pc.pool_mult))      # pool_mult 1 = the earlier pool
        lists = [sq[:k_v]] + [self._search(L2, {nm: e[j:j + 1] for nm, e in E.items()}, prior[0] + offs[j][0],
                                           prior[1] + offs[j][1], k_v) for j in range(len(specs))]
        return self.multicrop.vote(lists, [(0.0, 0.0)] + offs, L, L2, k_out=k_o), len(specs)

    def _window(self, de, dn, n, g):
        """n x n map window centred on map point (de, dn) at ground pixel g, stretched; + its valid mask."""
        ref = self.smap.read_square(de, dn, n * g, n)
        rm = ref > 0
        return stretch(ref, rm), rm

    @staticmethod
    def _reach_px(qm, uav):
        """Distance (pixels) from the drone pixel to the farthest valid pixel of the flattened frame."""
        ys, xs = np.nonzero(qm)
        return float(np.hypot(xs - uav[0], ys - uav[1]).max()) if len(xs) else 1.0

    def _check(self, fr, de, dn):
        """B's whole-frame CFOG search of the flattened frame around drone guess (de, dn). -> dict or None."""
        from pipelines.low_alt_blocks.samf_cfog.ppt.dense import match_dense
        pc = self.pc
        q, qm, uav, g, n = fr["q"], fr["qm"], fr["uav"], fr["g"], fr["n"]
        ref, rm = self._window(de, dn, n, g)
        if rm.mean() < 0.3:
            return None
        m = match_dense(q, qm, ref, rm, uav, rotations=fr["rots"], scales=fr["scs"], search=pc.check_search, feat=self.feat)
        if m is None:
            return None
        u = m["uav_ref_px"]
        return dict(e=float(de + (u[0] - (n - 1) / 2) * g), n=float(dn - (u[1] - (n - 1) / 2) * g),
                    score=float(m["score"]), rot=float(m["rot"]), scale=float(m["scale"]),
                    dx=float(m["dx"]), dy=float(m["dy"]), de0=float(de), dn0=float(dn))

    def _block_sig(self, fr, c, tol_m):
        """Block-binomial evidence (-log10 P of the agreement happening by luck) of a checked place; tolerance tol_m (metres) = the scoring sigma.
        Re-reads the place's window; same turn and size as its answer. Cached in c."""
        from pipelines.low_alt_blocks.samf_cfog.ppt.dense import block_agreement
        if "blk" not in c:
            ref, rm = self._window(c["de0"], c["dn0"], fr["n"], fr["g"])
            tol_px = max(tol_m / fr["g"], 1.0)
            bk = block_agreement(fr["q"], fr["qm"], ref, rm, fr["uav"], c, tol_px=tol_px, grid=self.pc.block_grid,
                                 detail=self.pc.block_fit_log, feat=self.feat)
            if self.pc.block_fit_log and bk.get("detail"):                 # logging only: where the blocks would put the drone (pipeline/block_fit.py)
                from .block_fit import estimators
                bk["fit"] = estimators(bk["detail"], (c["dx"], c["dy"]), tol_px, fr["uav"], c["de0"], c["dn0"], fr["g"], fr["n"])
            c["blk"] = bk
        return c["blk"]

    # ---------------------------------------------------------------------------------------------------------
    def _restrict_to(self, L):
        """The retrieval models whose index has tile size L. A frame whose size is missing in some model's index (e.g. a 905 m tile when the
        Config A index was built up to 640 m) is searched with the models that do have it instead of failing. Returns the list (maybe empty)."""
        return [m for m in self.retr if float(L) in m[2].levels]

    def __call__(self, img, r) -> dict:
        keep = (self.retr, self.model, self.index)
        try:
            return self._run(img, r)
        finally:
            self.retr, self.model, self.index = keep

    def _run(self, img, r) -> dict:
        from pipelines.low_alt_blocks.samf_cfog.ppt.scoring import ps_sigma
        pc, T = self.pc, {}
        t0 = time.perf_counter()
        out = dict(status="no_match", lat=np.nan, lon=np.nan, confidence=0.0)
        p = self.prep(img, r)
        L = p["size_m"]
        have = self._restrict_to(L)
        if not have:
            out.update(reason=f"no index for size {L}")
            return out
        if len(have) < len(self.retr):                              # some model has no index of this size: search with the others
            self.retr, self.model, self.index = have, have[0][1], have[0][2]
            out["models_used"] = "+".join(m[0] for m in have)
        start = to_map_xy(self.smap, [r["lat_sc"]], [r["lon_sc"]])[0]
        prior = start + np.array([p["off_e"], p["off_n"]])       # where the crop centre would be at the start point
        out.update(size_m=L, off_e=p["off_e"], off_n=p["off_n"], h_agl=p["h_agl"], gsd=p["gsd"],
                   tilt_deg=p["tilt_deg"], valid_frac=p["valid_frac"])
        T["prep"] = time.perf_counter() - t0
        tb = time.perf_counter() if pc.budget_after_prep else t0         # where the check budget starts

        # --- retrieval: search + vote -> places (crop-centre positions)
        t = time.perf_counter()
        qes = self._embed_all(lambda n: self._copies(p, n=n) if (pc.query_rots and pc.query_scales)
                              else [self._square(p["_flat"], p["_cpx"], p["crop_px"], n)[0]])
        k_sq = int(round(pc.max_checks * pc.pool_mult))           # the search returns pool_mult x the places that can be checked; the cut to max_checks comes AFTER the CFOG ordering
        sq = self._search(L, qes, prior[0], prior[1], k_sq)
        sq_scores = [round(float(d["score"]), 4) for d in sq]
        T["search"] = time.perf_counter() - t
        t = time.perf_counter()
        vt, n_crops = self._vote(p, sq, prior)
        T["vote"] = time.perf_counter() - t
        out["n_crops"] = n_crops
        cands = [dict(d, src="sq", src_rank=i) for i, d in enumerate(sq)] + \
                [dict(d, src="vote", src_rank=i) for i, d in enumerate(vt)]
        for j, d in enumerate(cands):
            d.update(cid=j, tile_side=L)

        # --- order (nothing dropped, nothing moved), then merge close places and keep the first max_checks
        t = time.perf_counter()
        if cands:
            side = p["crop_px"]
            nq = min(side, pc.cfog_px)
            qf, qfm = self._square(p["_flat"], p["_cpx"], side, nq)
            ranked = self.rr(cands, qf, w_desc=0.5, q_mask=qfm, q_gsd=L / nq)
            by_id = {d["cid"]: d.get("peak", -1.0) for d in ranked}
            for d in cands:
                d["peak"] = float(by_id.get(d["cid"], -1.0))
            cands.sort(key=lambda d: -d["peak"])
        places = []
        for d in cands:
            if all(math.hypot(d["centre_e"] - o["centre_e"], d["centre_n"] - o["centre_n"]) > pc.merge_frac * L
                   for o in places):
                places.append(d)
        places = places[:pc.max_checks]
        T["order"] = time.perf_counter() - t

        # --- precise check of every place, with the block evidence test on the best place so far
        t = time.perf_counter()
        q, qm, win = p["_flat"]
        g = p["gsd"]
        uav = win.origin_px
        H, W = qm.shape
        rots, scs = search_lists(self._reach_px(qm, uav), pc.check_rot_range, pc.check_scale_range, pc.check_tol_px)
        ext = max(uav[0], W - 1 - uav[0], uav[1], H - 1 - uav[1]) * g * max(scs)
        half = ext + pc.check_margin_frac * L
        fr = dict(q=q.astype(np.float32), qm=qm, uav=uav, g=g, n=int(round(2 * half / g)), rots=rots, scs=scs)
        sig = float(ps_sigma(r["alt"], r["cam_fx"]))
        tol_m = max(sig, g)                                          # a block agrees within the scoring sigma (>= 1 ground pixel)
        rival_dist = 8.0 * sig                                       # logged lead only: a different place = farther than 8 sigma (the -20 boundary)
        sig_thr = math.log10(max(len(places), 1) / pc.derived_eps)   # P(luck) <= eps / places: Bonferroni over the places to check
        checked, stop = [], "all"

        def lead(c):
            riv = [o["score"] for o in checked
                   if o is not c and math.hypot(o["e"] - c["e"], o["n"] - c["n"]) > rival_dist]
            return c["score"] - (max(riv) if riv else 0.0)

        for k, d in enumerate(places):
            if time.perf_counter() - tb > pc.time_budget_s:
                stop = f"time after {k}"
                break
            de, dn = d["centre_e"] - p["off_e"], d["centre_n"] - p["off_n"]      # drone guess at this place
            c = self._check(fr, de, dn)
            if c is None:
                continue
            c.update(src=d["src"], src_rank=d["src_rank"], order=k, peak=d.get("peak"),
                     t=round(time.perf_counter() - t0, 2))
            checked.append(c)
            b = max(checked, key=lambda x: x["score"])               # the current best place's blocks are tested once (cached)
            if self._block_sig(fr, b, tol_m)["sig"] >= sig_thr:
                stop = f"blocks after {k + 1}"
                break
        T["check"] = time.perf_counter() - t
        out.update(n_places=len(places), n_checked=len(checked), stop=stop)
        off = np.array([p["off_e"], p["off_n"]])
        out["cands"] = dict(sq_score=sq_scores, prep_t=p.get("prep_t"),
                            sq=[(d["centre_e"], d["centre_n"]) for d in sq],
                            vote=[(d["centre_e"], d["centre_n"]) for d in vt],
                            cfog=[(d["centre_e"], d["centre_n"]) for d in places],
                            fine=[(c["e"] + off[0], c["n"] + off[1], c["score"], c["rot"], c["scale"], c["order"], c["t"])
                                  for c in sorted(checked, key=lambda x: -x["score"])])
        if not checked:
            out.update(reason="no candidate", seconds=T, total_s=time.perf_counter() - t0)
            return out

        # --- answer: the best place if its evidence passes, else no match
        t = time.perf_counter()
        best = max(checked, key=lambda x: x["score"])
        bk = self._block_sig(fr, best, tol_m)
        ok = bool(bk["sig"] >= sig_thr)
        gap = lead(best)                                             # logged only
        out["cands"]["blocks_best"] = dict(bk, thr=float(sig_thr), tol_m=float(tol_m), n_places=len(places))
        T["decide"] = time.perf_counter() - t
        lon, lat = self.to_ll.transform(best["e"], best["n"])
        out.update(est_lat=float(lat), est_lon=float(lon), score=best["score"], gap=float(gap), heading=best["rot"],
                   scale=best["scale"], tol_m=tol_m, src=best["src"], src_rank=best["src_rank"], check_order=best["order"],
                   sigma_m=sig)
        if ok:
            out.update(status="ok", lat=float(lat), lon=float(lon), confidence=float(min(1.0, best["score"] + gap)))
        else:
            out["reason"] = "blocks"
        t_log = 0.0
        if pc.log_all_crops:                                         # calibration only, after the decision, not counted in total_s: the evidence of EVERY checked place
            tl = time.perf_counter()
            try:
                out["cands"]["blocks"] = [(c["e"] + off[0], c["n"] + off[1], c["score"], c["order"], self._block_sig(fr, c, tol_m)["sig"],
                                           self._block_sig(fr, c, tol_m)["n_agree"], self._block_sig(fr, c, tol_m)["n_use"],
                                           self._block_sig(fr, c, tol_m)["p0"]) for c in checked]
            except Exception as ex:
                out["cands"]["blocks"] = f"{type(ex).__name__}: {ex}"
            t_log = time.perf_counter() - tl
            T["log_blocks"] = t_log
        out.update(seconds=T, total_s=time.perf_counter() - t0 - t_log)
        return out
