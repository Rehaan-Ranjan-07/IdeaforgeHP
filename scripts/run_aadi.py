"""AADI pipeline on a folder of frames + the organisers' metadata CSV -> predictions CSV (whole-area mode).

    python scripts/run_aadi.py --images <frames dir> --meta <metadata.csv> --map <map1.tif,map2.tif> --area-radius 5000 --out pred.csv

Coarse search -> relative gap (s1 - s2) / s1 of the two best coarse scores:
    > 0.227  answer = the best coarse peak
    <= 0.227 reverse CFOG + ZNCC among the top 4 coarse peaks; answer = the peak whose cut-out patch matches the photo best
No fine search, no crop spread test, no re-check, no refinement. Every frame is answered.
Uses lat_sc / lon_sc as the search centre (never the ground truth). With lat_gtruth / lon_gtruth in the metadata the end of the run
prints the competition score (error <= 1/2/4/8 sigma = +10/+6/+3/0, beyond 8 sigma = -20).

Output columns: filename, status (ok / no_match), lat, lon, path (coarse_top1 / reverse_cfog / coarse_top1_fallback), relgap,
rr_winner (coarse rank, 1-based, of the answered peak), rr_patch (its mean patch score), rr_wins, coarse_gsd, n_coarse, t_coarse,
t_reverse, ms, cands ([lat, lon, coarse score, mean patch score or null] per coarse peak), edge.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppt.search.aadi import AadiLocator  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--images", required=True, help="folder with the frames (raw 16-bit, single channel)")
    ap.add_argument("--meta", required=True, help="metadata CSV (organisers' columns, lat_sc / lon_sc = start point)")
    ap.add_argument("--map", required=True, help="map file(s), comma separated (read as one map)")
    ap.add_argument("--dem", default="", help="folder with Copernicus GLO-30 tiles (height above the ground under the drone); "
                    "leave out for no DEM (metadata altitude, flat ground)")
    ap.add_argument("--area-radius", type=float, default=5000.0, help="search the square start +- this (m); 5000 = tested")
    ap.add_argument("--out", default="pred_aadi.csv")
    ap.add_argument("--n", type=int, default=0, help="only the first n frames")
    ap.add_argument("--resume", action="store_true", help="keep the frames already in --out and run only the missing ones")
    ap.add_argument("--map-offset", default="", help="known map shift 'N,E' metres (default 0)")
    ap.add_argument("--no-map-pyramid", action="store_true", help="do not use the pre-shrunk map copies (scripts/prepare_map.py)")
    ap.add_argument("--edge-ksize", type=int, default=5, choices=(3, 5), help="CFOG derivative kernel: 5 = sobel5 (default)")
    ap.add_argument("--area-pool", type=int, default=2, help="pooled coarse fingerprint K (2 = tested; low frames only)")
    ap.add_argument("--gap-thr", type=float, default=0.227, help="relative-gap threshold between 'coarse winner' and 'reverse CFOG'")
    ap.add_argument("--topn", type=int, default=4, help="coarse peaks given to the reverse CFOG")
    ap.add_argument("--frac", type=int, default=4, help="reverse CFOG window = n / frac of the photo footprint")
    ap.add_argument("--loc-px", type=int, default=8, help="reverse CFOG: local search radius around the expected place (photo px)")
    ap.add_argument("--select", default="patch", choices=("patch", "wins"),
                    help="patch = highest mean patch score (default); wins = most pair wins, ties by patch score")
    a = ap.parse_args()

    off = [float(v) for v in a.map_offset.split(",")] if a.map_offset else None
    dem = None
    if a.dem:
        if Path(a.dem).is_dir():
            dem = a.dem
        else:
            sys.exit(f"DEM folder {a.dem} not found (leave out --dem to run without a DEM)")
    loc = AadiLocator(a.map.split(","), dem_dir=dem, area_radius_m=a.area_radius, area_pool=a.area_pool, edge_ksize=a.edge_ksize,
                      map_offset_ne=off, map_pyramid=not a.no_map_pyramid, gap_thr=a.gap_thr, topn=a.topn, frac=a.frac,
                      loc_px=a.loc_px, select=a.select)
    print(f"AADI | whole-area +-{a.area_radius:g} m | CFOG sobel{a.edge_ksize} | relgap <= {a.gap_thr} -> reverse CFOG on top {a.topn} "
          f"(window n/{a.frac}, select {a.select}) | DEM: {dem or 'none'}", flush=True)

    meta = pd.read_csv(a.meta)
    if a.n:
        meta = meta.head(a.n)
    rows = []
    if a.resume and Path(a.out).is_file():
        done = pd.read_csv(a.out)
        done = done[done.filename.isin(set(meta.filename))]
        rows = done.to_dict("records")
        print(f"resume: {len(rows)} frames already in {a.out}", flush=True)
    have = {x["filename"] for x in rows}
    todo = [r for r in meta.itertuples(index=False) if r.filename not in have]
    for k, r in enumerate(todo, start=len(rows)):
        img = cv2.imread(str(Path(a.images) / r.filename), cv2.IMREAD_UNCHANGED)
        if img is None:
            sys.exit(f"cannot read {Path(a.images) / r.filename}")
        o = loc.locate(img, r._asdict())
        rows.append(dict(filename=r.filename, **o))
        print(f"  {k + 1}/{len(meta)} {r.filename[:6]} alt {getattr(r, 'alt', float('nan')):.0f} m: {o['status']} "
              f"[{o['path']}, relgap {o['relgap']:.3f}], {o['ms'] / 1000:.1f} s", flush=True)
        if (k + 1) % 10 == 0:
            pd.DataFrame(rows).to_csv(a.out, index=False)
    d = pd.DataFrame(rows)
    d.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(d)} frames, answered {(d.status == 'ok').sum()} "
          f"(coarse top 1: {(d.path == 'coarse_top1').sum()}, reverse CFOG: {(d.path == 'reverse_cfog').sum()}), "
          f"median {d.ms.median() / 1000:.1f} s/frame")
    if {"lat_gtruth", "lon_gtruth"} <= set(meta.columns):
        from ppt.scoring import accuracy_score, error_m, ps_points, ps_sigma
        m = meta[["filename", "lat_gtruth", "lon_gtruth", "alt", "cam_fx"]].merge(d, on="filename", suffixes=("_m", ""))
        alt = m["alt_m"] if "alt_m" in m else m["alt"]
        pts = ps_points(error_m(m.lat.values, m.lon.values, m.lat_gtruth.values, m.lon_gtruth.values),
                        ps_sigma(alt.values, m.cam_fx.values))
        print(f"score {accuracy_score(pts):.3f} (wrong {(pts == -20).sum()} of {len(m)})")
        for p, g in m.assign(pts=pts).groupby("path"):
            print(f"  {p}: {len(g)} frames, points {int(g.pts.sum())}, wrong {int((g.pts == -20).sum())}")


if __name__ == "__main__":
    main()
