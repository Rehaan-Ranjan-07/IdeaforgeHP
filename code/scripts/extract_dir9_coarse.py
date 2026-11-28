"""Per-direction (9 CFOG channels) split of the COARSE score of the top-4 coarse peaks: no fine search at all.

    python scripts/extract_dir9_coarse.py --images <dir> --meta <csv> --map a.tif[,b.tif] [--dem <dir>] --out dir9c.csv
                                          [--edge-ksize 5] [--pred <pred.csv for a check>] [--n 5] [--resume]

Runs only the coarse stage (ppt.search.area.area_coarse) of the pipeline and, right where it picks its peaks, splits each
peak's score into the 9 orientation channels:
    s = sum_k c_k,  c_k = sum_pixels Qz_k * Rz_k / sqrt(e_q * e_r)      (Qz: zero-mean frame features of the winning
    turn / scale try at coarse size; Rz: zero-mean map features under it; e: energies)
It hooks the three GPU helpers of area.py (ref_spectra_gpu, score_map_gpu / coarse_peaks_gpu, peaks_gpu) without changing
the search: same peaks, same scores. In a pipeline run the same dot products would cost a few milliseconds per peak.
Columns: filename, rank (0 = best coarse peak), coarse (score), sum_c (must equal coarse), c0..c8.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ppt.search.area as A  # noqa: E402
from ppt.maps.geo import LocalFrame  # noqa: E402
from ppt.search.locate import Locator  # noqa: E402

STASH = {}
CAP = []


def _split(R, rv, mean, Qz, qm, x0, y0):
    h, w = qm.shape
    patch = R[y0:y0 + h, x0:x0 + w]
    rm = rv[y0:y0 + h, x0:x0 + w].astype(np.float32)
    Rz = (patch - mean) * rm[..., None]
    e_q = float((Qz.astype(np.float64) ** 2).sum())
    e_r = float(((Rz.astype(np.float64) ** 2).sum(-1) * qm).sum())
    num = (Qz.astype(np.float64) * Rz).sum((0, 1))
    return num / np.sqrt(max(e_q * e_r, 1e-9))


def install():
    orig_spec, orig_score, orig_peaks, orig_cpeaks = A.ref_spectra_gpu, A.score_map_gpu, A.peaks_gpu, A.coarse_peaks_gpu

    def spec(R, rmask):
        import torch
        Rn = R.detach().cpu().numpy() if isinstance(R, torch.Tensor) else np.asarray(R)
        rm = np.asarray(rmask, bool)
        STASH.update(R=Rn, rv=rm, mean=(Rn[rm].mean(0) if rm.any() else np.zeros(Rn.shape[-1], np.float32)))
        return orig_spec(R, rmask)

    def score_map(spec_, templates, min_overlap=0.85, band_bits=None):
        best, tag = orig_score(spec_, templates, min_overlap, band_bits)
        STASH.update(templates=templates, tag=tag)
        return best, tag

    def peaks(score, k, nms_px):
        out = orig_peaks(score, k, nms_px)
        tag, tmpl = STASH["tag"], STASH["templates"]
        CAP.clear()
        for x, y, v in out:
            Qz, qm, _, (ux, uy), _ = tmpl[int(tag[y, x])]
            CAP.append((v, _split(STASH["R"], STASH["rv"], STASH["mean"], Qz, qm, x - ux, y - uy)))
        return out

    def cpeaks(R, rmask, templates, k, nms_px, min_overlap=0.85):
        out = orig_cpeaks(R, rmask, templates, k, nms_px, min_overlap)
        CAP.clear()
        Rn = R.detach().cpu().numpy() if hasattr(R, "detach") else np.asarray(R)
        rm = np.asarray(rmask, bool)
        mean = Rn[rm].mean(0)
        for x, y, v, rot in out:
            Qz, qm, _ = next(t for t in templates if t[2] == rot)
            CAP.append((v, _split(Rn, rm, mean, Qz, qm, x, y)))
        return out
    A.ref_spectra_gpu, A.score_map_gpu, A.peaks_gpu, A.coarse_peaks_gpu = spec, score_map, peaks, cpeaks


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--images", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--dem", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--edge-ksize", type=int, default=5, choices=(3, 5))
    ap.add_argument("--pred", default="", help="optional: a pred.csv with `cands`, to print the check against its coarse scores")
    ap.add_argument("--only", default="", help="comma separated filenames")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    install()
    loc = Locator(a.map.split(","), dem_dir=a.dem or None, area_radius_m=5000.0, topk=4, area_pool=2, edge_ksize=a.edge_ksize)
    meta = pd.read_csv(a.meta)
    if a.only:
        meta = meta[meta.filename.isin(a.only.split(","))]
    if a.n:
        meta = meta.head(a.n)
    logged = {}
    if a.pred:
        import json
        p = pd.read_csv(a.pred)
        logged = {r.filename: sorted([c[2] for c in json.loads(r.cands)], reverse=True)[:4] for r in p.itertuples()}
    rows = pd.read_csv(a.out).to_dict("records") if a.resume and Path(a.out).is_file() else []
    done = {r["filename"] for r in rows}
    t0 = time.perf_counter(); worst = 0.0
    for k, r in enumerate(meta.itertuples(index=False)):
        if r.filename in done:
            continue
        m = r._asdict()
        img = cv2.imread(str(Path(a.images) / r.filename), cv2.IMREAD_UNCHANGED)
        fr = LocalFrame(float(m["lat_sc"]), float(m["lon_sc"]), loc.map.crs)
        hfn = loc.height_fn(m, fr)
        F_raw = loc.frame_from_meta(img, m, ground=None)[0]

        def frame_fn(ne_map, F_raw=F_raw, hfn=hfn):
            if ne_map is None or hfn is None:
                return F_raw
            return replace(F_raw, h=float(hfn(np.asarray(ne_map, float).reshape(1, 2))[0]))
        sampler = lambda w, fr=fr: loc.map.sample_window(fr, w)  # noqa: E731
        CAP.clear(); STASH.clear()
        cands, info = A.area_coarse(frame_fn, sampler, loc.off.copy(), loc.area_radius_m, height_fn=hfn, **loc.coarse_kw)
        info.pop("_F0", None)
        for rk, (v, c) in enumerate(CAP[:4]):
            rows.append(dict(filename=r.filename, rank=rk, coarse=float(v), sum_c=float(c.sum()), **{f"c{i}": float(c[i]) for i in range(9)}))
            if r.filename in logged and rk < len(logged[r.filename]):
                worst = max(worst, abs(v - logged[r.filename][rk]), abs(c.sum() - v))
        if (k + 1) % 5 == 0:
            pd.DataFrame(rows).to_csv(a.out, index=False)
            print(f"  {k + 1}/{len(meta)} frames, {(time.perf_counter() - t0) / 60:.1f} min, worst |coarse - logged| or |sum_c - coarse| so far {worst:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out, len(rows), "rows; worst deviation", round(worst, 5))


if __name__ == "__main__":
    main()
