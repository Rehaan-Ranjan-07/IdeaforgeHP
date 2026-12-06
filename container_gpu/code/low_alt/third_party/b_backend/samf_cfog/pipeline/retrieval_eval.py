"""Retrieval-only comparison of embedders on one site: is the true place in the search list, and how fast is the query side.

For every frame (prep = the plain path: ortho + 1-99 % stretch, as configured) each model embeds its own 9 query copies (headings -3/0/+3 deg x
sizes 1.00/1.05/1.10, at the model's own input size), scores the tiles of the frame's size in the 5 km circle around the start in its own
whitened index (+ neighbour smoothing), and takes the top K places. Then the models are fused:

  single           each model alone (free once the indexes exist)
  rrf              each model's list, merged by reciprocal rank (their way)
  avgz / avgraw    per-tile scores averaged on the shared tile grid: z-scored per model first (avgz) or as they are (avgraw)

A place is right when its centre is within max(0.4 x tile size, 50 m) of the truth's crop centre (as in pipeline.compare). Reported: the true
place in the first 8 / 25 / 50 places (top K), adaptive K at --gap (keep 8 when the best leads the second by >= gap, else all K; only where the
score is a cosine: singles and avgraw), and the seconds of the query embedding per frame. Truth is read only here.

    python -m pipeline.retrieval_eval --images <dir> --meta moved.csv --map A.tif,B.tif --config cfg_d1.json \\
        --swin-ckpt s.pth --index-swin <dir> --configa-ckpt c.pth --index-configa <dir> --out <dir> [--n 12]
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

BANDS = ((0, 150), (150, 250), (250, 350), (350, 500))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--config", required=True, help="the D1 PipeConfig JSON (index_dir = the D1 index)")
    ap.add_argument("--swin-ckpt", required=True)
    ap.add_argument("--index-swin", required=True)
    ap.add_argument("--configa-ckpt", required=True)
    ap.add_argument("--index-configa", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="only n frames, spread over altitude (0 = all)")
    ap.add_argument("--alt-max", type=float, default=500.0)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--gap", type=float, default=0.04)
    a = ap.parse_args()

    import cv2
    from prep.tiles import to_map_xy
    from .embedders import INPUT_PX, make_embedder
    from .fusion import fuse_scores, hits_from_scores, rrf
    from .locate import Index, Locator
    from .settings import PipeConfig

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pc = PipeConfig.load(a.config)
    maps = a.map.split(",")
    t0 = time.time()
    loc = Locator(maps, pc)                                           # D1 model + D1 index + prep
    comps = {"d1": (loc.model, loc.index)}
    for name, ck, ix in (("swin", a.swin_ckpt, a.index_swin), ("configa", a.configa_ckpt, a.index_configa)):
        pcm = replace(pc, embedder=name, input_px=INPUT_PX[name], index_dir=ix,
                      swin_ckpt=ck if name == "swin" else "", configa_ckpt=ck if name == "configa" else "")
        comps[name] = (make_embedder(pcm), Index(ix, pcm))
    print(f"models loaded in {time.time() - t0:.0f} s: " + ", ".join(f"{m} ({e.dim}-d {e.input_px}px, sizes {idx.sizes()})"
                                                                      for m, (e, idx) in comps.items()), flush=True)
    models = list(comps)
    step = loc.index.step_frac

    d = pd.read_csv(a.meta)
    d = d[d.alt < a.alt_max].sort_values("alt")
    if a.n and a.n < len(d):
        d = d.iloc[np.linspace(0, len(d) - 1, a.n).round().astype(int)]
    combos = list(models) + [f"{'+'.join(sub)} {mode}" for sub in (("d1", "configa"), ("swin", "configa"), ("d1", "swin", "configa"))
                             for mode in ("rrf", "avgz", "avgraw")]
    rows = []
    for fi, r in enumerate(d.to_dict("records")):
        img = cv2.imread(str(Path(a.images) / r["filename"]), cv2.IMREAD_UNCHANGED)
        try:
            p = loc.prep(img, r)
        except Exception as e:                                        # an empty flatten etc.
            print(f"  {fi + 1}/{len(d)} prep failed: {e}", flush=True)
            continue
        L = float(p["size_m"])
        if any(L not in idx.levels for _, idx in comps.values()):
            rows.append(dict(filename=r["filename"], alt=r["alt"], size_m=L, skipped=True))
            continue
        start = to_map_xy(loc.smap, [r["lat_sc"]], [r["lon_sc"]])[0]
        prior = start + np.array([p["off_e"], p["off_n"]])
        tc = to_map_xy(loc.smap, [r["lat_gtruth"]], [r["lon_gtruth"]])[0] + np.array([p["off_e"], p["off_n"]])
        lim = max(0.4 * L, 50.0)
        res, hits = {}, {}
        for m, (emb, idx) in comps.items():
            t = time.perf_counter()
            ims = loc._copies(p, n=emb.input_px) if (pc.query_rots and pc.query_scales) else \
                [loc._square(p["_flat"], p["_cpx"], p["crop_px"], emb.input_px)[0]]
            qe = emb.queries(ims)
            t_emb = time.perf_counter() - t
            t = time.perf_counter()
            xy, s = idx.score_all(L, qe, prior[0], prior[1], pc.radius_m)
            res[m] = (xy, s, t_emb, time.perf_counter() - t)
            hits[m] = hits_from_scores(xy, s, L, a.k, pc.nms_frac)
        for sub in (("d1", "configa"), ("swin", "configa"), ("d1", "swin", "configa")):
            tag = "+".join(sub)
            hits[f"{tag} rrf"] = rrf([hits[m] for m in sub], tol=0.3 * L, k0=pc.rrf_k)[:a.k]
            for mode in ("avgz", "avgraw"):
                xy, s = fuse_scores([res[m][:2] for m in sub], step * L, mode)
                hits[f"{tag} {mode}"] = hits_from_scores(xy, s, L, a.k, pc.nms_frac)
        row = dict(filename=r["filename"], alt=r["alt"], size_m=L, skipped=False, n_tiles=len(res["d1"][1]))
        for c in combos:
            h = hits[c]
            rank = next((i for i, x in enumerate(h) if math.hypot(x["centre_e"] - tc[0], x["centre_n"] - tc[1]) <= lim), 10 ** 6)
            row[f"rank|{c}"] = rank
            if c in models or c.endswith("avgraw"):                   # a cosine-like score: adaptive K makes sense
                kept = 8 if (len(h) > 1 and h[0]["score"] - h[1]["score"] >= a.gap) else a.k
                row[f"adapt_hit|{c}"], row[f"adapt_n|{c}"] = float(rank < kept), kept
            used = c.split(" ")[0].split("+")
            row[f"t_embed|{c}"] = sum(res[m][2] for m in used)
        for m in models:
            row[f"t_search|{m}"] = res[m][3]
        rows.append(row)
        if fi % 25 == 0 or fi == len(d) - 1:
            print(f"  {fi + 1}/{len(d)} frames, truth in top 25: " + ", ".join(
                f"{c} {np.mean([x[f'rank|{c}'] < 25 for x in rows if not x['skipped']]):.2f}" for c in models), flush=True)
    F = pd.DataFrame(rows)
    F.to_csv(out / "retrieval_frames.csv", index=False)
    G = F[~F.skipped.astype(bool)]
    print(f"\n{len(G)} frames evaluated, {int(F.skipped.sum())} skipped (a size missing in an index)")
    tab = []
    for lo, hi in BANDS:
        g = G[(G.alt >= lo) & (G.alt < hi)]
        if not len(g):
            continue
        for c in combos:
            rk = g[f"rank|{c}"]
            row = dict(band=f"{lo}-{hi} m", combo=c, frames=len(g), top8=round(float((rk < 8).mean()), 3),
                       top25=round(float((rk < 25).mean()), 3), top50=round(float((rk < a.k).mean()), 3),
                       embed_s=round(float(g[f"t_embed|{c}"].mean()), 2))
            if f"adapt_hit|{c}" in g:
                row.update(adaptive_hit=round(float(g[f"adapt_hit|{c}"].mean()), 3), adaptive_list=round(float(g[f"adapt_n|{c}"].mean()), 1))
            tab.append(row)
    allrow = []
    for c in combos:
        rk = G[f"rank|{c}"]
        row = dict(band="ALL FRAMES", combo=c, frames=len(G), top8=round(float((rk < 8).mean()), 3), top25=round(float((rk < 25).mean()), 3),
                   top50=round(float((rk < a.k).mean()), 3), embed_s=round(float(G[f"t_embed|{c}"].mean()), 2))
        if f"adapt_hit|{c}" in G:
            row.update(adaptive_hit=round(float(G[f"adapt_hit|{c}"].mean()), 3), adaptive_list=round(float(G[f"adapt_n|{c}"].mean()), 1))
        allrow.append(row)
    T = pd.DataFrame(allrow + tab)
    T.to_csv(out / "retrieval_table.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\n=== the true place in the search list (all frames) ===")
    print(pd.DataFrame(allrow).drop(columns=["band"]).to_string(index=False))
    for lo, hi in BANDS:
        sub = T[T.band == f"{lo}-{hi} m"]
        if len(sub):
            print(f"\n=== height {lo}-{hi} m ({int(sub.frames.iloc[0])} frames) ===")
            print(sub.drop(columns=["band", "frames"]).to_string(index=False))
    by = []
    for sz, g in G.groupby("size_m"):
        for c in combos:
            by.append(dict(size_m=sz, combo=c, frames=len(g), top25=round(float((g[f"rank|{c}"] < 25).mean()), 3)))
    B = pd.DataFrame(by).pivot(index="combo", columns="size_m", values="top25").reindex(combos)
    print("\n=== top 25 by tile size (m) ===")
    print(B.to_string())
    (out / "retrieval_table.txt").write_text(T.to_string(index=False), encoding="utf-8")
    json.dump(dict(k=a.k, gap=a.gap, models=models, sizes={m: idx.sizes() for m, (e, idx) in comps.items()}), open(out / "retrieval_meta.json", "w"))


if __name__ == "__main__":
    main()
