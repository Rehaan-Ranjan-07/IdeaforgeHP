"""Tile consensus of candidate places (experiment, does not change the pipeline).

    python scripts/tile_consensus.py --images <dir> --meta <csv> --pred <pred.csv with cands> --map a.tif,b.tif
                                     [--dem <dir>] [--edge-ksize 5] --only f1,f2,... --out tiles.csv [--resume]

Idea (spatial verification / Hough voting, as in keypoint matching): the coarse and fine CFOG scores are one number for the
whole photo, so one strong ridge or road can carry a look-alike. Here the flattened photo is cut into a grid x grid lattice
of tiles and EVERY TILE IS SEARCHED ON ITS OWN over a wide window (+-search_m, default 250 m) around a candidate place. Each
tile's best shift is a vote for where the drone is. At the true place most tiles vote for the same spot; at a look-alike
only the tiles that hold the shared feature do, the rest scatter.

Anchors per frame: the would-be answer of the pipeline (lat_answer / lon_answer) and the top-4 logged coarse candidates.
Per anchor: the precise check of the pipeline is repeated (same window +-fine_m, same 17-turn walk, same ground height) to
get the turn and exact position; then the tiles of the turned frame are matched in the wide window.
Columns: filename, anchor (answer / c0..c3), lat, lon, fine, rot, gsd, sigma, n_tiles, tiles (JSON list per tile:
[dn, de, score, ratio] = tile vote minus the anchor position, metres; tile peak score; peak / second peak), t_s.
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
from ppt.matching.dense import RefFFT, _turn, match_translation  # noqa: E402
from ppt.scoring import ps_sigma  # noqa: E402
from ppt.search.area import ROTATIONS_WIDE, features, flatten  # noqa: E402
from ppt.search.locate import Locator  # noqa: E402
from ppt.search.pipeline import localize_dense, reference_window  # noqa: E402


def tile_votes(Fc, sampler, est_ne, rot, gsd, mo, search_m, grid, frac, min_fill=0.5):
    """Votes of the grid x grid tiles of the flattened, turned frame in a +-search_m window around est_ne."""
    q, qm, uav = flatten(Fc, gsd, mo)
    qq, mm = _turn(q, qm, uav, rot, 1.0)
    Q = features(qq, mm)
    win = reference_window(Fc, est_ne, gsd, search_m, mo)
    ref, rv = sampler(win)
    if not np.any(rv):
        return []
    rf = RefFFT(features(ref, rv), rv)
    ys, xs = np.nonzero(mm)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    th, tw = max(8, int((y1 - y0) * frac)), max(8, int((x1 - x0) * frac))
    out = []
    for yc in np.linspace(y0 + th / 2, y1 - th / 2, grid):
        for xc in np.linspace(x0 + tw / 2, x1 - tw / 2, grid):
            ya, xa = int(round(yc - th / 2)), int(round(xc - tw / 2))
            m = np.zeros_like(mm)
            m[ya:ya + th, xa:xa + tw] = mm[ya:ya + th, xa:xa + tw]
            if m.sum() < min_fill * th * tw:
                continue
            r = match_translation(None, m, None, None, Qdesc=Q, min_overlap=0.5, ref_fft=rf, exclude_px=5)
            if r is None:
                continue
            ne = win.px_to_ne(np.asarray(uav, float) + np.array([r["dx"], r["dy"]]))[0]
            out.append([round(float(ne[0] - est_ne[0]), 1), round(float(ne[1] - est_ne[1]), 1),
                        round(float(r["score"]), 4), round(float(r["ratio"]), 3)])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--images", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--dem", default="")
    ap.add_argument("--edge-ksize", type=int, default=5, choices=(3, 5))
    ap.add_argument("--only", default="", help="comma separated filenames, or @file with one per line")
    ap.add_argument("--grid", type=int, default=3)
    ap.add_argument("--frac", type=float, default=0.45, help="tile size as a share of the frame side")
    ap.add_argument("--search-m", type=float, default=250.0, help="half size of the wide window the tiles search")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    loc = Locator(a.map.split(","), dem_dir=a.dem or None, area_radius_m=5000.0, topk=4, area_pool=2,
                  edge_ksize=a.edge_ksize)
    meta = pd.read_csv(a.meta).set_index("filename", drop=False)
    pred = pd.read_csv(a.pred)
    if a.only:
        names = Path(a.only[1:]).read_text().split() if a.only.startswith("@") else a.only.split(",")
        pred = pred[pred.filename.isin(set(names))]
    rows = pd.read_csv(a.out).to_dict("records") if a.resume and Path(a.out).is_file() else []
    done = {r["filename"] for r in rows}
    t0 = time.perf_counter()
    todo = [p for _, p in pred.iterrows() if p.filename not in done]
    for k, p in enumerate(todo):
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
        anchors = []
        if np.isfinite(p.lat_answer):
            anchors.append(("answer", float(p.lat_answer), float(p.lon_answer)))
        for rk, c in enumerate(json.loads(str(p.cands).replace("Infinity", "1e9"))[:4]):
            anchors.append((f"c{rk}", float(c[0]), float(c[1])))
        for name, la, lo in anchors:
            ta = time.perf_counter()
            ne = np.asarray(fr.latlon_to_ne(la, lo), float).reshape(-1)[:2] + loc.off
            Fc = frame_fn(ne)
            row = dict(filename=p.filename, anchor=name, lat=la, lon=lo)
            if not np.isfinite(Fc.h) or Fc.h < 20.0:
                rows.append(row)
                continue
            gsd = Fc.h / Fc.cam.fx
            d = localize_dense(Fc, sampler, ne, gsd, search_m=fine_m, max_off_nadir_deg=loc.mo, crop_test=False,
                               rotations=ROTATIONS_WIDE, scales=(1.0,), feat=features, try_search="c2f")
            if not d.get("success"):
                rows.append(row)
                continue
            est = np.array([d["est_n"], d["est_e"]])
            tiles = tile_votes(Fc, sampler, est, float(d["dense_rot"]), gsd, loc.mo, a.search_m, a.grid, a.frac)
            row.update(fine=float(d["dense_score"]), rot=float(d["dense_rot"]), gsd=gsd,
                       sigma=float(ps_sigma(Fc.h, Fc.cam.fx)), est_shift_m=float(np.hypot(*(est - ne))),
                       n_tiles=len(tiles), tiles=json.dumps(tiles), t_s=time.perf_counter() - ta)
            rows.append(row)
        if (k + 1) % 5 == 0 or k + 1 == len(todo):
            pd.DataFrame(rows).to_csv(a.out, index=False)
            el = time.perf_counter() - t0
            print(f"  {k + 1}/{len(todo)} frames, {el / 60:.1f} min, {el / (k + 1):.1f} s/frame", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out, len(rows), "rows")


if __name__ == "__main__":
    main()
