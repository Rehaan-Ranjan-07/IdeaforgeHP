"""Height-scale (barometric temperature) sweep at the pipeline's answer (experiment, does not change the pipeline).

    python scripts/height_scale_sweep.py --images <dir> --meta <csv> --pred <pred.csv> --map a.tif,b.tif [--dem <dir>]
                                         [--only @frames.txt] --out sweep.csv [--resume]

Why: the tile votes of right answers fan outwards by ~2.7% of their distance from the photo centre (photo flattened too
small), and the leftover sideways error goes with Delta_h x tan(roll). Both fit a flying height that is a few % too low.
A barometric altitude (height above take-off) is only right at the standard-atmosphere temperature; in warmer air the
true height is larger by about T / T_ISA (same lapse rate assumed):

    f(T) = (T + 273.15) / (288.15 - 0.0065 x z_takeoff)        alt_used = f x alt

Per frame and per f (T = 20, 30, 40, 50 C, plus f = 1 exactly): the metadata alt is scaled by f, and the
pipeline's final step is repeated at its answer: precise check (+-fine_m window, 17-turn walk, ground height from the DEM
at the answer) + block-fit tilt refinement (as area_fine), then the 3 x 3 tile votes around the precise position.
The coarse search and the choice of candidate are NOT redone (they are run with f = 1).
Columns: filename, T, f, h, score, rot, n_pre/e_pre (precise check), n_post/e_post (after refinement), refined,
lat/lon pre & post, tiles JSON [dn, de, score, ratio, off_n, off_e] (vote minus precise position; tile centre minus photo
centre, metres, map axes), t_s.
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
sys.path.insert(0, str(ROOT / "code" if (ROOT / "code" / "ppt").is_dir() else ROOT))   # Colab bundle: <root>/code/ppt

from ppt.maps.geo import LocalFrame  # noqa: E402
from ppt.matching.dense import RefFFT, _turn, match_translation  # noqa: E402
from ppt.search.area import ROTATIONS_WIDE, features, flatten  # noqa: E402
from ppt.search.locate import Locator  # noqa: E402
from ppt.search.pipeline import localize_dense, reference_window  # noqa: E402

TEMPS_C = [20, 30, 40, 50]


def factor(T, z0):
    return (T + 273.15) / (288.15 - 0.0065 * z0)


def tile_votes_off(frame, sampler, est_ne, rot, gsd, mo, search_m=250.0, grid=3, frac=0.45, min_fill=0.5):
    """As ppt.search.tiles.tile_votes, plus each tile's centre offset from the photo centre (map axes, metres)."""
    q, qm, uav = flatten(frame, gsd, mo)
    qq, mm = _turn(q, qm, uav, rot, 1.0)
    if not mm.any():
        return []
    Q = features(qq, mm)
    win = reference_window(frame, est_ne, gsd, search_m, mo)
    ref, rv = sampler(win)
    if not np.any(rv):
        return []
    rf = RefFFT(features(ref, rv), rv)
    ys, xs = np.nonzero(mm)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    th, tw = max(8, int((y1 - y0) * frac)), max(8, int((x1 - x0) * frac))
    uav = np.asarray(uav, float)
    c0 = win.px_to_ne(uav.reshape(1, 2))[0]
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
            ne = win.px_to_ne(uav + np.array([r["dx"], r["dy"]]))[0]
            # centre of the tile's valid pixels, as a map offset from the photo centre (pixel differences, same grid)
            ty, tx = np.nonzero(m)
            off = win.px_to_ne(np.array([[tx.mean(), ty.mean()]]))[0] - c0
            out.append([round(float(ne[0] - est_ne[0]), 2), round(float(ne[1] - est_ne[1]), 2), round(float(r["score"]), 4),
                        round(float(r["ratio"]), 3), round(float(off[0]), 1), round(float(off[1]), 1)])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("images", "meta", "pred", "map", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--dem", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    loc = Locator(a.map.split(","), dem_dir=a.dem or None, area_radius_m=5000.0, topk=4, area_pool=2)
    meta = pd.read_csv(a.meta).set_index("filename", drop=False)
    pred = pd.read_csv(a.pred)
    pred = pred[np.isfinite(pred.lat_answer)]
    if a.only:
        names = Path(a.only[1:]).read_text().split() if a.only.startswith("@") else a.only.split(",")
        pred = pred[pred.filename.isin(set(names))]
    rows = pd.read_csv(a.out).to_dict("records") if a.resume and Path(a.out).is_file() else []
    done = {r["filename"] for r in rows}
    todo = [p for _, p in pred.iterrows() if p.filename not in done]
    t0 = time.perf_counter()
    for k, p in enumerate(todo):
        img = cv2.imread(str(Path(a.images) / p.filename), cv2.IMREAD_UNCHANGED)
        m0 = meta.loc[p.filename].to_dict()
        fr = LocalFrame(float(m0["lat_sc"]), float(m0["lon_sc"]), loc.map.crs)
        sampler = lambda w, fr=fr: loc.map.sample_window(fr, w)  # noqa: E731
        gzf = loc.ground_z_fn(fr)
        ane = np.asarray(fr.latlon_to_ne(p.lat_answer, p.lon_answer), float).reshape(-1)[:2] + loc.off
        fine_m = max(60.0, 3 * float(p.coarse_gsd) + 30.0)
        z0 = float(m0.get("alt_takeoff_pt_dem", np.nan))
        z0 = z0 if np.isfinite(z0) else 0.0
        for T, f in [(np.nan, 1.0)] + [(T, factor(T, z0)) for T in TEMPS_C]:
            ta = time.perf_counter()
            m = dict(m0, alt=float(m0["alt"]) * f)
            hfn = loc.height_fn(m, fr)
            F = loc.frame_from_meta(img, m, ground=None)[0]
            if hfn is not None:
                F = replace(F, h=float(hfn(ane.reshape(1, 2))[0]))
            row = dict(filename=p.filename, T=T, f=round(f, 5), h=F.h)
            if not np.isfinite(F.h) or F.h < 20.0:
                rows.append(row)
                continue
            gsd = F.h / F.cam.fx
            d = localize_dense(F, sampler, tuple(ane), gsd, search_m=fine_m, max_off_nadir_deg=loc.mo, crop_test=False,
                               rotations=ROTATIONS_WIDE, scales=(1.0,), feat=features, try_search="c2f", refine=True,
                               ground_z_fn=gzf)
            if not d.get("success"):
                rows.append(row)
                continue
            pre = np.array([d.get("est_ppt_n", d["est_n"]), d.get("est_ppt_e", d["est_e"])])
            post = np.array([d["est_n"], d["est_e"]])
            la, lo = fr.ne_to_latlon(np.vstack([pre, post]) - loc.off)
            tiles = tile_votes_off(F, sampler, pre, float(d["dense_rot"]), gsd, loc.mo)
            row.update(score=float(d["dense_score"]), rot=float(d["dense_rot"]), n_pre=pre[0], e_pre=pre[1],
                       n_post=post[0], e_post=post[1], refined=bool(d.get("refined", False)),
                       n_blocks=int(d.get("n_blocks", 0)), lat_pre=float(la[0]), lon_pre=float(lo[0]),
                       lat_post=float(la[1]), lon_post=float(lo[1]), n_tiles=len(tiles), tiles=json.dumps(tiles),
                       t_s=time.perf_counter() - ta)
            rows.append(row)
        if (k + 1) % 5 == 0 or k + 1 == len(todo):
            pd.DataFrame(rows).to_csv(a.out, index=False)
            el = time.perf_counter() - t0
            print(f"  {k + 1}/{len(todo)} frames, {el / 60:.1f} min, {el / (k + 1):.1f} s/frame", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out, len(rows), "rows")


if __name__ == "__main__":
    main()
