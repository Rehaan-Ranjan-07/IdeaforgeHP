"""Step 3: the two checks.

Check 1: cosine similarity between each north-up UAV query and its
ground-truth tile: a tile cut exactly on the true image centre, north-up,
with the query's own footprint, through the same 256 px resize.

Check 2: R@1/5/10/20. Candidates: every tile of the level closest to the
query's footprint whose centre is within 5 km + half a tile of the predicted
image centre P = prior position (metadata.csv prior_lat/lon) + M4 offset.
Each tile's score is its cosine with the query, or, when the queries file
has `emb_inv` (q01 / q01b now write it), the higher of its cosines with the
query and with the inverted query (bright and dark swapped). The ranking
then goes through duplicate removal (nms): walking down the scores, a tile
is kept only if its centre is more than NMS_FRAC x footprint from every tile
already kept, so the top K are K different places. A top-K tile is a hit if
its centre is within 50 m of the true image centre (SAMF's validation
threshold), or, second definition, within one tile step (0.4 x footprint).

Truth is used only to cut the check-1 tile and label hits. Ranking never
sees it. In d1 the prior equals the truth for every frame.

true image centre C = true UAV position D + M4 offset (C - D).

    .venv/bin/python q03_eval.py            # queries.npz  -> summary_nms.json, results_nms.csv, sheets_nms/
    .venv/bin/python q03_eval.py direct     # queries_direct.npz -> summary_direct_nms.json, ...
"""
import sys
import csv
import json
import math
import os

import cv2
import numpy as np
import rasterio
from rasterio.windows import Window

from common import MAPS, MODELS, OUT, RADIUS_M, alt_bins, priors, to_utm, truth
from geoloc import camera, sat_tiles, uav_query
# from geoloc.samf_embed import SamfEmbedder       # SAMF (kept, not used while the M1 DINOv2+VLAD
                                                     # experiment below is active)
from geoloc.retrieval_model import get_embedder_cls
SamfEmbedder = get_embedder_cls()                   # SAMF by default; GEOLOC_RETRIEVAL_MODEL=dinov2 swaps it

KS = (1, 5, 10, 20)
HIT_M = 50.0
N_SHEETS = 8
NMS_FRAC = 1.0          # kept tiles are more than 1 x footprint apart (new_pipeline's retrieve.py)


def unit(x, chunk=1024):
    """L2-normalise rows into a new float32 array. Done in row chunks, so a large tile level or
    candidate subset (e.g. 72k x 24576 DINOv2-VLAD) never has a second full-size float32 copy of the
    WHOLE input alive at once (fixed 25 Nov 2026: the dtype cast itself used to run unchunked, on the
    whole array, before the per-chunk division loop below -- defeating the point and causing an OOM on
    large DINOv2 candidate sets; now the cast is chunked too). Each row's norm does not depend on the
    chunking, so the result is bit-identical to the one-shot version."""
    x = np.asarray(x)
    if x.ndim < 2:
        x = np.asarray(x, np.float32)
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    out = np.empty(x.shape, np.float32)
    for i in range(0, len(x), chunk):
        part = np.array(x[i:i + chunk], np.float32)
        part /= np.maximum(np.linalg.norm(part, axis=-1, keepdims=True), 1e-12)
        out[i:i + chunk] = part
    return out


def nms(xy, radius, k=None):
    """Greedy duplicate removal. xy: tile centres sorted best score first.
    A tile is kept only if it is more than `radius` from every tile already
    kept. Returns the kept positions in score order; `k` stops after that
    many (q04_vote_cfog.py only ever wants the first few)."""
    alive = np.ones(len(xy), bool)
    keep = []
    for i in range(len(xy)):
        if not alive[i]:
            continue
        keep.append(i)
        if k is not None and len(keep) == k:
            break
        alive &= np.hypot(xy[:, 0] - xy[i, 0], xy[:, 1] - xy[i, 1]) > radius
    return np.array(keep, int)


def cut(srcs, x, y, side_m, tad):
    """Tile of side_m metres centred on UTM (x, y), from the first map with
    enough data there. Returns (256 px tile or None, raw window)."""
    for src in srcs:
        n = round(side_m / src.transform.a)
        r, c = src.index(x, y)
        r0, c0 = r - n // 2, c - n // 2
        if r0 < 0 or c0 < 0 or r0 + n > src.height or c0 + n > src.width:
            continue
        win = src.read(1, window=Window(c0, r0, n, n))
        q, _ = sat_tiles.tile_to_samf_px(win, src.nodata, tad)
        if q is not None:
            return q, win
    return None, None


def main():
    var = sys.argv[1] if len(sys.argv) > 1 else ""
    sfx = f"_{var}" if var else ""
    osfx = f"{sfx}_nms"                              # outputs: the earlier summary/results/sheets stay as they are
    Q = np.load(os.path.join(OUT, f"queries{sfx}.npz"))
    names = list(Q["filename"])
    qemb = unit(Q["emb"])
    inv = "emb_inv" in Q.files
    qinv = unit(Q["emb_inv"]) if inv else None
    if not inv:
        print(f"queries{sfx}.npz has no emb_inv (made before q01/q01b embedded the inverted query): "
              "scoring with the normal query only", flush=True)
    levels = [np.load(os.path.join(OUT, "tiles", f)) for f in sorted(os.listdir(os.path.join(OUT, "tiles")))]
    lv_foot = np.array([float(L["footprint_m"]) for L in levels])
    lv_emb = [unit(L["emb"]) for L in levels]
    lv_xy = [L["utm"] for L in levels]

    t = truth()
    D = to_utm([t[n][0] for n in names], [t[n][1] for n in names])
    off = np.stack([Q["offset_e_m"], Q["offset_n_m"]], axis=1)       # UTM x = east, y = north
    C = D + off
    p = priors()
    P = to_utm([p[n][0] for n in names], [p[n][1] for n in names]) + off   # image centre if the drone were at the prior

    tad = uav_query.load_tad(MODELS)
    samf = SamfEmbedder(MODELS)
    srcs = [rasterio.open(p) for p in MAPS]

    # check 1: ground-truth tiles
    gt_tiles = []
    for i in range(len(names)):
        q, _ = cut(srcs, C[i, 0], C[i, 1], float(Q["footprint_m"][i]), tad)
        gt_tiles.append(q)
    ok = [i for i, q in enumerate(gt_tiles) if q is not None]
    gt_emb = np.zeros_like(qemb)
    for s in range(0, len(ok), 64):
        idx = ok[s:s + 64]
        gt_emb[idx] = unit(samf.tiles01([gt_tiles[i] for i in idx]))
    ok_gt = np.array([q is not None for q in gt_tiles])
    cos_gt_n = (qemb * gt_emb).sum(1)
    cos_gt_i = (qinv * gt_emb).sum(1) if inv else np.full(len(names), -np.inf)
    cos_gt = np.where(ok_gt, np.maximum(cos_gt_n, cos_gt_i), np.nan)     # the same score the ranking uses

    # check 2: retrieval within 5 km of the prior, duplicates removed
    out = []
    for i, name in enumerate(names):
        k = int(np.argmin(np.abs(np.log(lv_foot / Q["footprint_m"][i]))))
        cand = np.where(np.linalg.norm(lv_xy[k] - P[i], axis=1) <= RADIUS_M + lv_foot[k] / 2)[0]
        s_n = lv_emb[k][cand] @ qemb[i]
        s_i = lv_emb[k][cand] @ qinv[i] if inv else np.full(len(cand), -np.inf, np.float32)
        sims = np.maximum(s_n, s_i)                     # best of the two polarities per tile
        srt = np.argsort(-sims)
        all_order = cand[srt]
        kept = srt[nms(lv_xy[k][all_order], NMS_FRAC * lv_foot[k])]
        order = cand[kept]                              # distinct places, best first
        dist_all = np.linalg.norm(lv_xy[k][all_order] - C[i], axis=1)
        dist = np.linalg.norm(lv_xy[k][order] - C[i], axis=1)
        stride = lv_foot[k] * sat_tiles.STRIDE_FRAC
        near = np.flatnonzero(dist <= stride)
        first_hit = int(near[0]) + 1 if len(near) else len(order) + 1   # rank of the first kept tile within one step
        # each frame's own focal length (older queries files lack it: the mid-eval camera's)
        meta = dict(alt=float(Q["alt"][i]),
                    cam_fx=float(Q["cam_fx"][i]) if "cam_fx" in Q.files else 200.2749481)
        rec = dict(filename=name, alt=float(Q["alt"][i]), footprint_m=float(Q["footprint_m"][i]),
                   level_m=float(lv_foot[k]), candidates=len(cand), distinct=len(order),
                   cos_gt=float(cos_gt[i]), gt_inv_better=bool(ok_gt[i] and cos_gt_i[i] > cos_gt_n[i]),
                   top1_cos=float(sims[kept[0]]), top1_inverted=bool(s_i[kept[0]] > s_n[kept[0]]),
                   top1_err_m=float(dist[0]), nearest_tile_m=float(dist_all.min()),
                   first_hit_rank=first_hit, has_50m=bool(dist_all.min() <= HIT_M),
                   top1_points=camera.points_for_error(float(dist[0]), meta))
        for K in KS:
            rec[f"R@{K}_50m"] = bool((dist[:K] <= HIT_M).any())
            rec[f"R@{K}_step"] = bool((dist[:K] <= stride).any())
        rec["_top5"] = order[:5].tolist()
        rec["_level"] = k
        out.append(rec)

    # summary
    def summ(rs):
        s = dict(frames=len(rs))
        c = np.array([r["cos_gt"] for r in rs], float)
        c = c[~np.isnan(c)]
        s["cos_gt_mean"], s["cos_gt_median"] = float(c.mean()), float(np.median(c))
        s["top1_cos_mean"] = float(np.mean([r["top1_cos"] for r in rs]))
        for K in KS:
            s[f"R@{K}_50m"] = float(np.mean([r[f"R@{K}_50m"] for r in rs]))
            s[f"R@{K}_step"] = float(np.mean([r[f"R@{K}_step"] for r in rs]))
        s["frames_with_tile_within_50m"] = int(sum(r["has_50m"] for r in rs))
        s["top1_err_median_m"] = float(np.median([r["top1_err_m"] for r in rs]))
        s["first_hit_rank_median"] = float(np.median([r["first_hit_rank"] for r in rs]))
        s["candidates_median"] = float(np.median([r["candidates"] for r in rs]))
        s["distinct_median"] = float(np.median([r["distinct"] for r in rs]))
        s["top1_inverted_frac"] = float(np.mean([r["top1_inverted"] for r in rs]))
        s["gt_inv_better_frac"] = float(np.mean([r["gt_inv_better"] for r in rs]))
        return s

    summary = dict(all=summ(out))
    for label, rs in alt_bins(out):
        summary[label] = summ(rs)
    lv_counts = {f"{lv_foot[k]:.0f}m": int(sum(r["_level"] == k for r in out)) for k in range(len(levels))}
    summary["queries_per_level"] = lv_counts
    with open(os.path.join(OUT, f"summary{osfx}.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    cols = [c for c in out[0] if not c.startswith("_")]
    with open(os.path.join(OUT, f"results{osfx}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)

    # sheets: query | ground-truth tile | top-5 tiles (green = within 50 m)
    sdir = os.path.join(OUT, f"sheets{osfx}")
    os.makedirs(sdir, exist_ok=True)
    pick = np.linspace(0, len(out) - 1, N_SHEETS).round().astype(int)
    for i in pick:
        r = out[i]
        stem = os.path.splitext(r["filename"])[0]
        panels = [cv2.imread(os.path.join(OUT, f"queries{sfx}", f"{stem}.png"), cv2.IMREAD_GRAYSCALE)]
        panels.append((gt_tiles[i] * 255).astype(np.uint8) if gt_tiles[i] is not None
                      else np.zeros((256, 256), np.uint8))
        k = r["_level"]
        for j in r["_top5"]:
            x, y = lv_xy[k][j]
            q, _ = cut(srcs, x, y, float(lv_foot[k]), tad)
            p = cv2.cvtColor((q * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            good = np.linalg.norm(lv_xy[k][j] - C[i]) <= HIT_M
            cv2.rectangle(p, (1, 1), (254, 254), (0, 200, 0) if good else (0, 0, 220), 3)
            panels.append(p)
        panels = [cv2.cvtColor(p, cv2.COLOR_GRAY2BGR) if p.ndim == 2 else p for p in panels]
        sheet = np.concatenate([np.pad(p, ((30, 4), (4, 4), (0, 0)), constant_values=255) for p in panels], 1)
        labels = ["query (north-up)", f"truth tile score {r['cos_gt']:.3f}"] + [f"top{n + 1}" for n in range(5)]
        for n, lab in enumerate(labels):
            cv2.putText(sheet, lab, (n * 264 + 8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        cv2.imwrite(os.path.join(sdir, f"{stem}_alt{r['alt']:.0f}.png"), sheet)

    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
