"""Per-direction (9 CFOG channels) scores of every coarse candidate of every frame, from the logged candidates.

    python scripts/extract_dir9.py --images <dir> --meta <csv> --pred <pred.csv with cands> --map a.tif,b.tif [--dem <dir>]
                                   --out dir9.csv [--n 5] [--resume]

For each frame and each of its top-4 coarse candidates (as logged in `cands`) the precise check of the pipeline is repeated
(ppt.search.area.area_fine: same frame, same ground height, same window, same 17-turn walk) and the winning try's match is
split into the 9 orientation channels. CFOG's score is a normalised correlation summed over the 9 channels:
    score = sum_k c_k,  c_k = sum_pixels Qz_k * Rz_k / sqrt(e_q * e_r)      (Qz, Rz: zero-mean features; e: energies)
so c_k is channel k's share of the fine score (k = 0..8: unsigned directions, 20 degrees apart). Also saved: the direction
mix of the frame (q_k = share of the template's feature energy in direction k) and of the map under it (r_k).
Columns: filename, rank (coarse order, 0 = best), coarse, fine_logged, fine, c0..c8, q0..q8, r0..r8, n_q.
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
from ppt.search.area import ROTATIONS_WIDE, features  # noqa: E402
from ppt.search.locate import Locator  # noqa: E402
from ppt.search.pipeline import localize_dense  # noqa: E402


def split_channels(args, mt):
    """Per-channel split of the winning match of a localize_dense(..., crop_later=True) state."""
    q, qmask, ref_img, ref_valid, origin, m, kw, gsd = args
    qq, mm, Q = m["_turned"]
    R = kw["Rdesc"]
    rm = ref_valid
    Rz = (R - R[rm].mean(0)) * rm[..., None]
    qmf = mm.astype(np.float32)
    n_q = float(qmf.sum())
    Qz = (Q * qmf[..., None] - (Q * qmf[..., None]).sum((0, 1)) / n_q) * qmf[..., None]
    h, w = mm.shape
    ix, iy = int(round(m["dx"])), int(round(m["dy"]))
    iy = min(max(iy, 0), R.shape[0] - h); ix = min(max(ix, 0), R.shape[1] - w)
    patch = Rz[iy:iy + h, ix:ix + w]
    e_q = float((Qz ** 2).sum())
    e_r = float(((patch ** 2).sum(-1) * qmf).sum())
    num_k = (Qz * patch).sum((0, 1))
    c = num_k / np.sqrt(max(e_q * e_r, 1e-9))
    qs = ((Q * qmf[..., None]) ** 2).sum((0, 1)) / max(n_q, 1.0)
    rp = R[iy:iy + h, ix:ix + w]
    rs = ((rp * qmf[..., None]) ** 2).sum((0, 1)) / max(n_q, 1.0)
    return c, qs, rs, n_q


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--images", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--dem", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--only", default="", help="comma separated filenames (default: all frames of --pred)")
    ap.add_argument("--edge-ksize", type=int, default=5, choices=(3, 5), help="5 = this pipeline, 3 = the base CFOG of the Changsha / Netherlands logs")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    loc = Locator(a.map.split(","), dem_dir=a.dem or None, area_radius_m=5000.0, topk=4, area_pool=2, edge_ksize=a.edge_ksize)
    meta = pd.read_csv(a.meta).set_index("filename", drop=False)
    pred = pd.read_csv(a.pred)
    if a.only:
        pred = pred[pred.filename.isin(a.only.split(","))]
    if a.n:
        pred = pred.head(a.n)
    rows = []
    if a.resume and Path(a.out).is_file():
        rows = pd.read_csv(a.out).to_dict("records")
    done = {r["filename"] for r in rows}
    t0 = time.perf_counter()
    for k, (_, p) in enumerate(pred.iterrows()):
        if p.filename in done:
            continue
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
        cands = json.loads(p.cands)
        for rk, c in enumerate(cands[:4]):
            ne = np.asarray(fr.latlon_to_ne(c[0], c[1]), float).reshape(-1)[:2] + loc.off
            Fc = frame_fn(ne)
            row = dict(filename=p.filename, rank=rk, coarse=c[2], fine_logged=c[3])
            if not np.isfinite(Fc.h) or Fc.h < 20.0:
                rows.append(row); continue
            t_a = time.perf_counter()
            d = localize_dense(Fc, sampler, ne, Fc.h / Fc.cam.fx, search_m=fine_m, max_off_nadir_deg=loc.mo, crop_test=False,
                               crop_later=True, rotations=ROTATIONS_WIDE, scales=(1.0,), feat=features, try_search="c2f")
            t_fine = time.perf_counter() - t_a
            args = d.get("_crop_args")
            if not d.get("success") or args is None:
                rows.append(row); continue
            t_b = time.perf_counter()
            cc, qs, rs, n_q = split_channels(args, None)
            t_split = time.perf_counter() - t_b
            row.update(fine=d["dense_score"], t_fine=t_fine, t_split=t_split, n_q=n_q, sum_c=float(cc.sum()), **{f"c{i}": float(cc[i]) for i in range(9)},
                       **{f"q{i}": float(qs[i]) for i in range(9)}, **{f"r{i}": float(rs[i]) for i in range(9)})
            rows.append(row)
        if (k + 1) % 5 == 0:
            pd.DataFrame(rows).to_csv(a.out, index=False)
            el = time.perf_counter() - t0
            print(f"  {k + 1}/{len(pred)} frames, {el / 60:.1f} min elapsed", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out, len(rows), "rows")


if __name__ == "__main__":
    main()
