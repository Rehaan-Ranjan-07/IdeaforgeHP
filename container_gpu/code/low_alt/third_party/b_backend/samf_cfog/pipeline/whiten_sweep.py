"""How many whitening directions to keep (whiten_dim)? Two map-only / retrieval-only tests.

  spectrum  per model, per tile size: the eigenvalue spectrum of the map tiles (no frames, no truth). Prints the variance explained at 256 / 512 / 1024 / 2048
            directions, how many directions reach 90 / 95 / 99 % of the variance, the effective rank (participation ratio), and the Gavish-Donoho optimal hard
            threshold rank (the number of singular values above the noise level for a low-rank + noise matrix with unknown noise: an indicative formula, not exact
            for embeddings).
  eval      the retrieval-only table (truth in the first 8 / 25 / 50 places, adaptive K hit rate) for every whiten_dim in --dims, for D1, Config A and D1 + Config A
            (per-tile scores averaged). The tile index is NOT rebuilt: only the whitening is learned again (cached as whiten_d<dim>.npz next to the index).
            The plain preprocessing (ortho + stretch), as the first retrieval comparison.

    python -m pipeline.whiten_sweep spectrum --index-d1 <dir> --index-configa <dir> --config cfg.json --out <dir> --site name
    python -m pipeline.whiten_sweep eval --images <dir> --meta moved.csv --map A.tif,B.tif --config cfg_d1.json --configa-ckpt c.pth --index-configa <dir> \\
        --dims 256,512,1024,2048 --out <dir> [--n 12] [--alt-max 500]

  nms       the minimum-distance rule that thins the tile scores into K separate places (nms_frac x the tile size, default 0.5): the retrieval-only table for
            several fractions, with the whitening, models and scores fixed (one pass per frame, only the thinning is repeated). Also reports how the thinning
            changes the adaptive-K decision (share of frames that keep 8) and how many near-duplicate places the first 8 contain.

    python -m pipeline.whiten_sweep nms --images <dir> --meta moved.csv --map A.tif,B.tif --config cfg_d1.json --configa-ckpt c.pth --index-configa <dir> \
        --dim 1024 --nms 0.4,0.5,0.6,0.7 --out <dir> [--n 12] [--alt-max 500]

Truth is read only in `eval` and `nms` to score.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

KS = (256, 512, 1024, 2048)


# ------------------------------------------------------------------------------------------------ spectrum
def spectrum_of(X):
    """X: (m, d) float32 torch tensor of tile embeddings. Returns (eigenvalues descending of the covariance, metrics dict)."""
    import torch
    m, d = X.shape
    X = X - X.mean(0, keepdim=True)
    G = (X @ X.T) / (m - 1) if m < d else (X.T @ X) / (m - 1)
    lam = torch.linalg.eigvalsh(G).flip(0).clamp_min(0).cpu().numpy().astype(np.float64)      # float32 on the GPU: fp64 is ~30x slower on a T4
    r = min(m - 1, d)                                  # the centred matrix has rank <= m - 1
    lam = lam[:r]
    tot = float(lam.sum())
    cum = np.cumsum(lam) / tot
    out = dict(m=m, d=d)
    for q in (0.90, 0.95, 0.99):
        out[f"k_var{int(q * 100)}"] = int(np.searchsorted(cum, q) + 1)
    for k in KS:
        kk = min(k, r)
        out[f"var@{k}"] = round(float(cum[kk - 1]), 4) if k <= r else np.nan
        out[f"lam_ratio@{k}"] = float(lam[kk - 1] / lam[0]) if k <= r else np.nan
    out["eff_rank"] = round(tot * tot / float((lam ** 2).sum()), 1)
    beta = min(m, d) / max(m, d)
    omega = 0.56 * beta ** 3 - 0.95 * beta ** 2 + 1.82 * beta + 1.43
    sv = np.sqrt(lam * (m - 1))
    out["rank_GD"] = int((sv > omega * np.median(sv)).sum())
    return lam, out


def spectrum_index(index_dir, pc, model, site, out_dir, n_sample=40000, seed=0):
    import torch
    from .locate import Index
    idx = Index(index_dir, replace(pc, whiten_dim=0))
    rows, curves = [], {}
    for L, (E, xy) in sorted(idx.levels.items()):
        n = E.shape[0]
        sel = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:min(n_sample, n)]
        X = (E[sel.to(E.device)] if isinstance(E, torch.Tensor) else torch.from_numpy(E[sel.numpy()])).float()
        if torch.cuda.is_available():
            X = X.cuda()
        t = time.time()
        lam, met = spectrum_of(X)
        rows.append(dict(site=site, model=model, size_m=L, n_tiles=n, **met))
        curves[f"L{L:g}"] = lam
        print(f"  {model} {L:g} m: {n} tiles, d={met['d']}, m={met['m']}, rank_GD {met['rank_GD']}, k95 {met['k_var95']}, "
              f"var@1024 {met['var@1024']}  ({time.time() - t:.0f} s)", flush=True)
        del X
        torch.cuda.empty_cache()
    np.savez(Path(out_dir) / f"spectrum_{site}_{model}.npz", **curves)
    del idx
    torch.cuda.empty_cache()
    return rows


def cmd_spectrum(a):
    from .settings import PipeConfig
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pc = PipeConfig.load(a.config)
    rows = spectrum_index(a.index_d1, pc, "d1", a.site, out) + spectrum_index(a.index_configa, pc, "configa", a.site, out)
    T = pd.DataFrame(rows)
    T.to_csv(out / f"spectrum_{a.site}.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(T.drop(columns=["site"]).round(3).to_string(index=False))


# ------------------------------------------------------------------------------------------------ eval
def cmd_eval(a):
    import cv2
    import torch
    from prep.tiles import to_map_xy
    from .embedders import INPUT_PX, make_embedder
    from .fusion import fuse_scores, hits_from_scores
    from .locate import Index, Locator
    from .settings import PipeConfig

    dims = [int(x) for x in a.dims.split(",")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pc = PipeConfig.load(a.config)
    loc = Locator(a.map.split(","), replace(pc, retrieval_models=()))          # D1 model + preprocessing; its own index is dropped below
    emb = {"d1": loc.model}
    loc.index, loc.retr = None, []
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    pcm = replace(pc, embedder="configa", input_px=INPUT_PX["configa"], index_dir=a.index_configa, configa_ckpt=a.configa_ckpt)
    emb["configa"] = make_embedder(pcm)
    t0 = time.time()
    ix = {}
    for D in dims:                                                             # ascending: the biggest index is loaded last
        ix["d1", D] = Index(pc.index_dir, replace(pc, whiten_dim=D))
        ix["configa", D] = Index(a.index_configa, replace(pcm, whiten_dim=D))
    print(f"models and {len(ix)} whitened indexes ready in {time.time() - t0:.0f} s", flush=True)
    step = ix["d1", dims[0]].step_frac
    combos = ["d1", "configa", "d1+configa"]

    d = pd.read_csv(a.meta)
    d = d[d.alt < a.alt_max].sort_values("alt")
    if a.n and a.n < len(d):
        d = d.iloc[np.linspace(0, len(d) - 1, a.n).round().astype(int)]
    rows = []
    for fi, r in enumerate(d.to_dict("records")):
        img = cv2.imread(str(Path(a.images) / r["filename"]), cv2.IMREAD_UNCHANGED)
        try:
            p = loc.prep(img, r)
        except Exception as e:
            print(f"  {fi + 1}/{len(d)} prep failed: {e}", flush=True)
            continue
        L = float(p["size_m"])
        if any(L not in x.levels for x in ix.values()):
            rows.append(dict(filename=r["filename"], alt=r["alt"], size_m=L, skipped=True))
            continue
        start = to_map_xy(loc.smap, [r["lat_sc"]], [r["lon_sc"]])[0]
        prior = start + np.array([p["off_e"], p["off_n"]])
        tc = to_map_xy(loc.smap, [r["lat_gtruth"]], [r["lon_gtruth"]])[0] + np.array([p["off_e"], p["off_n"]])
        lim = max(0.4 * L, 50.0)
        qe = {}
        for m, e in emb.items():
            ims = loc._copies(p, n=e.input_px) if (pc.query_rots and pc.query_scales) else [loc._square(p["_flat"], p["_cpx"], p["crop_px"], e.input_px)[0]]
            qe[m] = e.queries(ims)
        row = dict(filename=r["filename"], alt=r["alt"], size_m=L, skipped=False)
        for D in dims:
            res = {m: ix[m, D].score_all(L, qe[m], prior[0], prior[1], pc.radius_m) for m in emb}
            res["d1+configa"] = fuse_scores([res["d1"], res["configa"]], step * L, "avgraw")
            for c in combos:
                xy, s = res[c]
                h = hits_from_scores(xy, s, L, a.k, pc.nms_frac)
                rank = next((i for i, x in enumerate(h) if math.hypot(x["centre_e"] - tc[0], x["centre_n"] - tc[1]) <= lim), 10 ** 6)
                kept = 8 if (len(h) > 1 and h[0]["score"] - h[1]["score"] >= a.gap) else a.k
                row[f"rank|{c}|{D}"], row[f"adapt_hit|{c}|{D}"], row[f"adapt_n|{c}|{D}"] = rank, float(rank < kept), kept
        rows.append(row)
        if fi % 25 == 0 or fi == len(d) - 1:
            ok = [x for x in rows if not x["skipped"]]
            print(f"  {fi + 1}/{len(d)} frames; truth in top 25 at D=1024-ish: " + ", ".join(
                f"{c} {np.mean([x[f'rank|{c}|{dims[len(dims) // 2]}'] < 25 for x in ok]):.2f}" for c in combos), flush=True)
    F = pd.DataFrame(rows)
    F.to_csv(out / "sweep_frames.csv", index=False)
    G = F[~F.skipped.astype(bool)]
    tab = []
    bands = ((0, 150), (150, 250), (250, 350), (350, 500), (0, 10 ** 6))
    for lo, hi in bands:
        g = G[(G.alt >= lo) & (G.alt < hi)]
        if not len(g):
            continue
        for c in combos:
            for D in dims:
                rk = g[f"rank|{c}|{D}"]
                tab.append(dict(band="ALL" if hi == 10 ** 6 else f"{lo}-{hi} m", model=c, dim=D, frames=len(g),
                                top8=round(float((rk < 8).mean()), 3), top25=round(float((rk < 25).mean()), 3), top50=round(float((rk < a.k).mean()), 3),
                                adaptive_hit=round(float(g[f"adapt_hit|{c}|{D}"].mean()), 3), adaptive_list=round(float(g[f"adapt_n|{c}|{D}"].mean()), 1)))
    T = pd.DataFrame(tab)
    T.to_csv(out / "sweep_table.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    A = T[T.band == "ALL"]
    print(f"\n{len(G)} frames evaluated, {int(F.skipped.sum())} skipped")
    for col in ("adaptive_hit", "top25", "top8", "top50"):
        print(f"\n=== {col} (all frames): model x whitening dimension ===")
        print(A.pivot(index="model", columns="dim", values=col).reindex(combos).to_string())
    for b in T.band.unique():
        if b == "ALL":
            continue
        print(f"\n=== adaptive_hit, height {b} ===")
        print(T[T.band == b].pivot(index="model", columns="dim", values="adaptive_hit").reindex(combos).to_string())
    json.dump(dict(dims=dims, k=a.k, gap=a.gap), open(out / "sweep_meta.json", "w"))


def cmd_nms(a):
    import cv2
    import torch
    from prep.tiles import to_map_xy
    from .embedders import INPUT_PX, make_embedder
    from .fusion import fuse_scores, hits_from_scores
    from .locate import Index, Locator
    from .settings import PipeConfig

    fracs = [float(x) for x in a.nms.split(",")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pc = PipeConfig.load(a.config)
    loc = Locator(a.map.split(","), replace(pc, retrieval_models=()))
    emb = {"d1": loc.model}
    loc.index, loc.retr = None, []
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    pcm = replace(pc, embedder="configa", input_px=INPUT_PX["configa"], index_dir=a.index_configa, configa_ckpt=a.configa_ckpt)
    emb["configa"] = make_embedder(pcm)
    ix = {"d1": Index(pc.index_dir, replace(pc, whiten_dim=a.dim)), "configa": Index(a.index_configa, replace(pcm, whiten_dim=a.dim))}
    step = ix["d1"].step_frac
    combos = ["d1", "configa", "d1+configa"]
    d = pd.read_csv(a.meta)
    d = d[d.alt < a.alt_max].sort_values("alt")
    if a.n and a.n < len(d):
        d = d.iloc[np.linspace(0, len(d) - 1, a.n).round().astype(int)]
    rows = []
    for fi, r in enumerate(d.to_dict("records")):
        img = cv2.imread(str(Path(a.images) / r["filename"]), cv2.IMREAD_UNCHANGED)
        try:
            p = loc.prep(img, r)
        except Exception as e:
            print(f"  {fi + 1}/{len(d)} prep failed: {e}", flush=True)
            continue
        L = float(p["size_m"])
        if any(L not in x.levels for x in ix.values()):
            rows.append(dict(filename=r["filename"], alt=r["alt"], size_m=L, skipped=True))
            continue
        start = to_map_xy(loc.smap, [r["lat_sc"]], [r["lon_sc"]])[0]
        prior = start + np.array([p["off_e"], p["off_n"]])
        tc = to_map_xy(loc.smap, [r["lat_gtruth"]], [r["lon_gtruth"]])[0] + np.array([p["off_e"], p["off_n"]])
        lim = max(0.4 * L, 50.0)
        qe = {}
        for m, e in emb.items():
            ims = loc._copies(p, n=e.input_px) if (pc.query_rots and pc.query_scales) else [loc._square(p["_flat"], p["_cpx"], p["crop_px"], e.input_px)[0]]
            qe[m] = e.queries(ims)
        res = {m: ix[m].score_all(L, qe[m], prior[0], prior[1], pc.radius_m) for m in emb}
        res["d1+configa"] = fuse_scores([res["d1"], res["configa"]], step * L, "avgraw")
        row = dict(filename=r["filename"], alt=r["alt"], size_m=L, skipped=False)
        for c in combos:
            xy, sc = res[c]
            for f in fracs:
                h = hits_from_scores(xy, sc, L, a.k, f)
                rank = next((i for i, x in enumerate(h) if math.hypot(x["centre_e"] - tc[0], x["centre_n"] - tc[1]) <= lim), 10 ** 6)
                kept = 8 if (len(h) > 1 and h[0]["score"] - h[1]["score"] >= a.gap) else a.k
                top = np.array([[x["centre_e"], x["centre_n"]] for x in h[:8]]).reshape(-1, 2)
                dup = sum(1 for i in range(1, len(top)) if (np.hypot(*(top[:i] - top[i]).T) <= 0.6 * L).any())    # near-duplicates by a fixed yardstick
                tag = f"{c}|{f}"
                row[f"rank|{tag}"], row[f"adapt_hit|{tag}"], row[f"adapt_n|{tag}"] = rank, float(rank < kept), kept
                row[f"dup8|{tag}"], row[f"nhits|{tag}"] = dup, len(h)
                row[f"gap|{tag}"] = float(h[0]["score"] - h[1]["score"]) if len(h) > 1 else np.nan
        rows.append(row)
        if fi % 25 == 0 or fi == len(d) - 1:
            ok = [x for x in rows if not x["skipped"]]
            print(f"  {fi + 1}/{len(d)} frames; d1+configa truth in top 25: " + ", ".join(
                f"nms {f}: {np.mean([x[f'rank|d1+configa|{f}'] < 25 for x in ok]):.2f}" for f in fracs), flush=True)
    F = pd.DataFrame(rows)
    F.to_csv(out / "nms_frames.csv", index=False)
    G = F[~F.skipped.astype(bool)]
    tab = []
    for lo, hi in ((0, 150), (150, 250), (250, 350), (350, 500), (0, 10 ** 6)):
        g = G[(G.alt >= lo) & (G.alt < hi)]
        if not len(g):
            continue
        for c in combos:
            for f in fracs:
                t = f"{c}|{f}"
                rk = g[f"rank|{t}"]
                tab.append(dict(band="ALL" if hi == 10 ** 6 else f"{lo}-{hi} m", model=c, nms=f, frames=len(g),
                                top8=round(float((rk < 8).mean()), 3), top25=round(float((rk < 25).mean()), 3), top50=round(float((rk < a.k).mean()), 3),
                                adaptive_hit=round(float(g[f"adapt_hit|{t}"].mean()), 3), adaptive_list=round(float(g[f"adapt_n|{t}"].mean()), 1),
                                share_k8=round(float((g[f"adapt_n|{t}"] == 8).mean()), 3), dup_in_top8=round(float(g[f"dup8|{t}"].mean()), 2),
                                n_hits=round(float(g[f"nhits|{t}"].mean()), 1), median_gap=round(float(g[f"gap|{t}"].median()), 4)))
    T = pd.DataFrame(tab)
    T.to_csv(out / "nms_table.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    A = T[T.band == "ALL"]
    print(f"\n{len(G)} frames evaluated, {int(F.skipped.sum())} skipped")
    for col in ("top8", "top25", "top50", "adaptive_hit", "adaptive_list", "share_k8", "dup_in_top8", "n_hits", "median_gap"):
        print(f"\n=== {col} (all frames): model x nms fraction ===")
        print(A.pivot(index="model", columns="nms", values=col).reindex(combos).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("spectrum")
    s.add_argument("--index-d1", required=True)
    s.add_argument("--index-configa", required=True)
    s.add_argument("--config", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--site", required=True)
    e = sp.add_parser("eval")
    e.add_argument("--images", required=True)
    e.add_argument("--meta", required=True)
    e.add_argument("--map", required=True)
    e.add_argument("--config", required=True, help="the D1 PipeConfig JSON (index_dir = the D1 index)")
    e.add_argument("--configa-ckpt", required=True)
    e.add_argument("--index-configa", required=True)
    e.add_argument("--dims", default="256,512,1024,2048")
    e.add_argument("--out", required=True)
    e.add_argument("--n", type=int, default=0)
    e.add_argument("--alt-max", type=float, default=500.0)
    e.add_argument("--k", type=int, default=50)
    e.add_argument("--gap", type=float, default=0.04)
    n = sp.add_parser("nms")
    for x in ("--images", "--meta", "--map", "--config", "--configa-ckpt", "--index-configa", "--out"):
        n.add_argument(x, required=True)
    n.add_argument("--dim", type=int, default=1024)
    n.add_argument("--nms", default="0.4,0.5,0.6,0.7")
    n.add_argument("--n", type=int, default=0)
    n.add_argument("--alt-max", type=float, default=500.0)
    n.add_argument("--k", type=int, default=50)
    n.add_argument("--gap", type=float, default=0.04)
    a = ap.parse_args()
    {"spectrum": cmd_spectrum, "eval": cmd_eval, "nms": cmd_nms}[a.cmd](a)


if __name__ == "__main__":
    main()
