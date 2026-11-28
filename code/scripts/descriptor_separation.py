"""Which descriptor separates the true top-4 candidate from its look-alikes? (CFOG sobel5 vs MIND vs LSS vs phase
congruency, each with its own precise search + block votes.)

Input: a whole-area run log (pred.csv with the `cands` column: [lat, lon, coarse score, fine score, crop m] of every
coarse candidate, e.g. run_logs/rajasthan_182_this_folder = sobel5, top 4, relgap 0.227) + the metadata CSV with truth.
For every frame and each of its first 4 candidates, for each descriptor:
  precise check exactly like area_fine (localize_dense, +-fine_m window, 17 turns walked c2f, ground height at the
  candidate) but with feat=<descriptor> -> score, peak ratio (best / best >= 10 px away), position error to truth;
  block_vote with the same descriptor: local (+-8 px around the whole-frame shift) and global (whole window).
Writes one row per (frame, candidate, descriptor); `--analyze` prints the separation tables.

    python scripts/descriptor_separation.py --pred ../run_logs/rajasthan_182_this_folder/pred.csv \
        --meta ../data/test_sets/rajasthan_182_frames_800_2000m.csv --images <frames> --map a.tif,b.tif --dem <dem> \
        --out ../run_logs/descriptor_separation/rows.csv
    python scripts/descriptor_separation.py --analyze ../run_logs/descriptor_separation/rows.csv \
        --pred ../run_logs/rajasthan_182_this_folder/pred.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DESCS = ("cfog", "mind", "lss", "pc")


def run(a):
    from ppt.maps.geo import LocalFrame
    from ppt.matching.descriptors import DESCRIPTORS, block_vote
    from ppt.scoring import ps_sigma
    from ppt.search.area import ROTATIONS_WIDE, features
    from ppt.search.locate import Locator
    from ppt.search.pipeline import localize_dense

    feats = dict(cfog=features, **DESCRIPTORS)
    descs = [d for d in a.descs.split(",") if d]
    pred = pd.read_csv(a.pred)
    meta = pd.read_csv(a.meta)
    df = meta.merge(pred[["filename", "cands", "coarse_gsd", "relgap_stat" if "relgap_stat" in pred else "reject_stat"]]
                    .rename(columns={"reject_stat": "relgap_stat"}), on="filename")
    if a.only_hard:
        df = df[df.relgap_stat <= 0.227]
    if a.n:
        df = df.head(a.n)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {r["filename"] for r in rows}
    loc = Locator(a.map.split(","), dem_dir=a.dem or None, area_radius_m=5000, topk=4, edge_ksize=5,
                  reject_rule="relgap", height_temps_c=())
    sampler_of = lambda fr: (lambda w: loc.map.sample_window(fr, w))  # noqa: E731
    t_all = time.perf_counter()
    todo = [r for r in df.to_dict("records") if r["filename"] not in done]
    for k, m in enumerate(todo):
        t0 = time.perf_counter()
        img = cv2.imread(str(Path(a.images) / m["filename"]), cv2.IMREAD_UNCHANGED)
        fr = LocalFrame(float(m["lat_sc"]), float(m["lon_sc"]), loc.map.crs)
        frame_fn, _ = loc._frame_fn(img, m, fr)
        sampler = sampler_of(fr)
        tne = fr.latlon_to_ne(np.array([m["lat_gtruth"]]), np.array([m["lon_gtruth"]])).reshape(2)
        sig = float(ps_sigma(float(m["alt"]), float(m["cam_fx"])))
        cg = float(m["coarse_gsd"]) if np.isfinite(m["coarse_gsd"]) else 5.0
        fine_m = max(60.0, 3 * cg + 30.0)
        cands = json.loads(m["cands"].replace("Infinity", "1e309").replace("NaN", "null"))[:4]
        for ci, c in enumerate(cands):
            cne = fr.latlon_to_ne(np.array([c[0]]), np.array([c[1]])).reshape(2)
            Fc = frame_fn(cne)
            base = dict(filename=m["filename"], cand=ci, coarse=c[2], fine_logged=c[3] if c[3] is not None else np.nan,
                        cand_dist_m=float(np.hypot(*(cne - tne))), fine_m=fine_m, sigma_m=sig,
                        relgap=m["relgap_stat"], alt=m["alt"])
            if not np.isfinite(Fc.h) or Fc.h < 20:
                continue
            cache = {}
            for dn in descs:
                td = time.perf_counter()
                r = dict(base, desc=dn)
                try:
                    d = localize_dense(Fc, sampler, tuple(cne), Fc.h / Fc.cam.fx, search_m=fine_m,
                                       max_off_nadir_deg=60.0, ref_cache=cache, rotations=ROTATIONS_WIDE,
                                       try_search="c2f", crop_later=True, feat=feats[dn])
                except Exception as e:  # noqa: BLE001
                    print(f"    {dn} failed: {e}", flush=True)
                    d = {}
                if d.get("success"):
                    est = np.array([d["est_n"], d["est_e"]])
                    r.update(score=d["dense_score"], ratio=d["dense_ratio"], second=d["dense_second"],
                             rot=d["dense_rot"], est_err_m=float(np.hypot(*(est - tne))))
                    q, qm, ref, rv, uav, best, kw, gsd = d["_crop_args"]
                    kw = {k2: v for k2, v in kw.items() if k2 in ("Rdesc", "ref_fft", "feat")}
                    for tag, sp in (("loc", 8), ("glob", None)):
                        bv = block_vote(q, qm, ref, rv, best, grid=5, frac=0.4, search_px=sp, tol_px=2.0, **kw)
                        r.update({f"{k2}_{tag}": v for k2, v in bv.items()})
                r["t_s"] = time.perf_counter() - td
                rows.append(r)
        print(f"  {len(done) + k + 1}/{len(df)} {m['filename'][:6]} alt {m['alt']:.0f}: "
              f"{time.perf_counter() - t0:.1f} s", flush=True)
        if (k + 1) % 5 == 0:
            pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out} ({len(rows)} rows) in {(time.perf_counter() - t_all) / 60:.1f} min")


# ----------------------------------------------------------------------------- analysis
def _auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return np.nan
    allv = np.concatenate([pos, neg])
    rk = pd.Series(allv).rank().values
    return float((rk[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def analyze(path, out_md=None):
    d = pd.read_csv(path)
    # the true candidate: within the precise-check window of the truth (the precise search can reach it)
    d["true"] = d.cand_dist_m <= d.fine_m
    frames = d.groupby("filename").true.any()
    ok_frames = frames[frames].index
    d = d[d.filename.isin(ok_frames)].copy()
    d["hard"] = d.relgap <= 0.227
    for tag in ("loc", "glob"):
        if f"vote_{tag}" in d:
            d[f"score_x_vote_{tag}"] = d.score * d[f"vote_{tag}"]
    metrics = ["score", "ratio", "vote_loc", "wvote_loc", "vote_glob", "wvote_glob", "score_x_vote_glob",
               "neg_spread_glob"]
    d["neg_spread_glob"] = -d.get("spread_px_glob", np.nan)
    lines = []
    P = lines.append
    n_all = d.filename.nunique()
    P(f"frames with a true candidate in the top 4: {n_all} (of {frames.size}); hard (relgap <= 0.227): "
      f"{d[d.hard].filename.nunique()}\n")

    def table(sub, title):
        P(f"### {title}  ({sub.filename.nunique()} frames)\n")
        P("| descriptor | metric | top-1 of 4 | AUC true vs look-alike | median margin (true - best wrong) |")
        P("|---|---|---|---|---|")
        base = sub[sub.desc == sub.desc.iloc[0]]
        for mname, col in (("coarse (logged)", "coarse"), ("fine (logged, CFOG)", "fine_logged")):
            t1, auc, mg = _sep(base, col)
            P(f"| run log | {mname} | {t1} | {auc:.3f} | {mg:+.4f} |")
        for dn in DESCS:
            s = sub[sub.desc == dn]
            if s.empty:
                continue
            for col in metrics:
                if col not in s or s[col].isna().all():
                    continue
                t1, auc, mg = _sep(s, col)
                P(f"| {dn} | {col} | {t1} | {auc:.3f} | {mg:+.4f} |")
        P("")

    table(d, "All frames with a true candidate")
    table(d[d.hard], "Hard frames: relgap <= 0.227 (look-alike coarse peaks)")
    wrong = [f for f, g in d[d.desc == d.desc.iloc[0]].groupby("filename")
             if not g.loc[g.coarse.idxmax(), "true"]]
    table(d[d.filename.isin(wrong)], "Frames where the coarse rank-1 is wrong")
    txt = "\n".join(lines)
    print(txt)
    if out_md:
        Path(out_md).write_text(txt, encoding="utf-8")


def _sep(s, col):
    t1, n, margins = 0, 0, []
    for _, g in s.groupby("filename"):
        g = g[np.isfinite(g[col])]
        if not g.true.any() or g.true.all() or g.empty:
            continue
        n += 1
        if g.true.loc[g[col].idxmax()]:
            t1 += 1
        margins.append(g[g.true][col].max() - g[~g.true][col].max())
    auc = _auc(s[s.true][col], s[~s.true][col])
    return f"{t1}/{n} ({100 * t1 / max(n, 1):.0f}%)", auc, float(np.median(margins)) if margins else np.nan


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred")
    ap.add_argument("--meta")
    ap.add_argument("--images")
    ap.add_argument("--map")
    ap.add_argument("--dem", default="")
    ap.add_argument("--out", default="../run_logs/descriptor_separation/rows.csv")
    ap.add_argument("--descs", default=",".join(DESCS))
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--only-hard", action="store_true")
    ap.add_argument("--analyze", default="")
    ap.add_argument("--md", default="")
    a = ap.parse_args()
    if a.analyze:
        analyze(a.analyze, a.md or None)
    else:
        run(a)
