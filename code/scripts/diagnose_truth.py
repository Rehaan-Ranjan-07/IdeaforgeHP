"""Why is a frame wrong? Score the TRUE position with the pipeline's own checks and compare with what won.

    python scripts/diagnose_truth.py --images <dir> --meta <csv> --pred <pred.csv> --map a.tif,b.tif [--dem <dir>]
                                     --only @frames.txt --out diag.csv

Per frame (truth = lat_gtruth / lon_gtruth, used here ONLY for diagnosis):
  coarse_truth   best coarse score within 100 m of the truth (coarse search of a +-300 m square around it, same settings as
                 the 5 km search; the coarse cell is the photo's own pixel at these heights, so the score is the one the
                 full search would give there)
  fine_truth     precise-check score at the truth (+-fine_m window, 17-turn walk), fine_rot_truth its best turn
  fine_off_m     how far the precise check at the truth moved from the truth (large = nothing matches there)
  tile_truth     tile consensus at the truth (2 sigma)
  s1..s4         the run's coarse scores; fine_ans = fine score of the answer; truth_rank = rank of the truth in the
                 logged top 4 (-1 = not listed)
Reading: coarse_truth >= s4 but not listed -> search defect; coarse_truth < s4 -> look-alikes outscore the truth in CFOG;
fine_truth < fine_ans -> even the precise score prefers the look-alike (the photo matches the map badly there).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppt.maps.geo import LocalFrame  # noqa: E402
from ppt.scoring import ps_sigma  # noqa: E402
from ppt.search.area import ROTATIONS_WIDE, area_coarse, features  # noqa: E402
from ppt.search.locate import Locator  # noqa: E402
from ppt.search.pipeline import localize_dense  # noqa: E402
from ppt.search.tiles import answer_consensus  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("images", "meta", "pred", "map", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--dem", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--edge-ksize", type=int, default=5, choices=(3, 5))
    a = ap.parse_args()
    loc = Locator(a.map.split(","), dem_dir=a.dem or None, area_radius_m=5000.0, topk=4, area_pool=2,
                  edge_ksize=a.edge_ksize)
    meta = pd.read_csv(a.meta).set_index("filename", drop=False)
    pred = pd.read_csv(a.pred)
    if a.only:
        names = Path(a.only[1:]).read_text().split() if a.only.startswith("@") else a.only.split(",")
        pred = pred[pred.filename.isin(set(names))]
    rows = []
    t0 = time.perf_counter()
    for k, (_, p) in enumerate(pred.iterrows()):
        img = cv2.imread(str(Path(a.images) / p.filename), cv2.IMREAD_UNCHANGED)
        m = meta.loc[p.filename].to_dict()
        fr = LocalFrame(float(m["lat_sc"]), float(m["lon_sc"]), loc.map.crs)
        hfn = loc.height_fn(m, fr)
        F_raw = loc.frame_from_meta(img, m, ground=None)[0]

        def frame_fn(ne_map, F_raw=F_raw, hfn=hfn):
            if ne_map is None or hfn is None:
                return F_raw
            return replace(F_raw, h=float(hfn(np.asarray(ne_map, float).reshape(1, 2))[0]))
        sampler = lambda w, fr=fr: loc.map.sample_window(fr, w)  # noqa: E731
        fine_m = max(60.0, 3 * float(p.coarse_gsd) + 30.0)
        tne = np.asarray(fr.latlon_to_ne(m["lat_gtruth"], m["lon_gtruth"]), float).reshape(-1)[:2] + loc.off
        cands = json.loads(str(p.cands).replace("Infinity", "1e9"))
        s = [c[2] for c in cands] + [np.nan] * 4
        rank = -1
        for i, c in enumerate(cands[:4]):
            cne = np.asarray(fr.latlon_to_ne(c[0], c[1]), float).reshape(-1)[:2] + loc.off
            if np.hypot(*(cne - tne)) <= fine_m:
                rank = i
                break
        row = dict(filename=p.filename, alt=m["alt"], pitch=m["pitch"], roll=m["roll"], yaw=m["yaw"],
                   truth_in_square=m.get("truth_in_square", np.nan), truth_rank=rank,
                   s1=s[0], s2=s[1], s3=s[2], s4=s[3], fine_ans=p.score, decided_by=p.decided_by)
        # coarse score at the truth
        cc, info = area_coarse(frame_fn, sampler, tuple(tne), 300.0, topk=4, height_fn=hfn, **{
            k2: v for k2, v in loc.coarse_kw.items() if k2 != "topk"})
        info.pop("_F0", None)
        near = [c for c in cc if np.hypot(*(np.asarray(c["ne"]) - tne)) <= 100.0]
        row.update(coarse_truth=max((c["score"] for c in near), default=np.nan),
                   coarse_best_300=cc[0]["score"] if cc else np.nan,
                   coarse_truth_off_m=(min(np.hypot(*(np.asarray(c["ne"]) - tne)) for c in near) if near else np.nan),
                   coarse_gsd_truth=info.get("coarse_gsd", np.nan))
        # precise check at the truth
        Ft = frame_fn(tne)
        row["h_truth"] = Ft.h
        d = localize_dense(Ft, sampler, tuple(tne), Ft.h / Ft.cam.fx, search_m=fine_m, max_off_nadir_deg=loc.mo,
                           crop_test=True, rotations=ROTATIONS_WIDE, scales=(1.0,), feat=features, try_search="c2f")
        if d.get("success"):
            sig = float(ps_sigma(Ft.h, Ft.cam.fx))
            row.update(fine_truth=d["dense_score"], fine_rot_truth=d["dense_rot"],
                       fine_off_m=float(np.hypot(d["est_n"] - tne[0], d["est_e"] - tne[1])),
                       fine_off_sigma=float(np.hypot(d["est_n"] - tne[0], d["est_e"] - tne[1])) / sig,
                       crop_truth_m=d.get("crop_max_m", np.nan), sigma=sig)
        t = answer_consensus(frame_fn, sampler, tne, fine_m, ROTATIONS_WIDE, max_off_nadir_deg=loc.mo)
        row["tile_truth"] = t["tile_cons"]
        rows.append(row)
        print(f"  {k + 1}/{len(pred)} {p.filename[:6]} alt {m['alt']:.0f}: rank {rank}, coarse truth "
              f"{row['coarse_truth']:.3f} vs s1 {s[0]:.3f} s4 {s[3]:.3f}, fine truth {row.get('fine_truth', np.nan):.3f} "
              f"vs answer {p.score:.3f}, tile truth {row['tile_truth']:.2f}  ({time.perf_counter() - t0:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out, len(rows))


if __name__ == "__main__":
    main()
