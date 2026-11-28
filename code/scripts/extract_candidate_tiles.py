"""Cut the top-4 candidate tiles of every frame out of a whole-area run log, so candidate metrics can be computed
on another machine without the maps / DEM (zips/candidate_metrics).

Per frame -> one compressed npz with, for each of its first 4 coarse candidates (run log `cands` column):
  q, qmask, uav_px      the IR frame flattened (PPT) with the ground height AT that candidate (DEM), at its own ground
                        pixel gsd = h / fx - exactly what area_fine's precise check matches
  ref, ref_valid        the map window of that precise check (footprint + fine_m margin around the candidate)
  wide, wide_valid      the same with a 250 m margin (the pipeline's re-check window): uniqueness in the neighbourhood
  meta (json)           candidate / truth / window geometry (map-frame metres, origin = the search centre lat_sc, lon_sc)

    python scripts/extract_candidate_tiles.py --pred ../run_logs/rajasthan_182_this_folder/pred.csv \
        --meta ../data/test_sets/rajasthan_182_frames_800_2000m.csv --images <frames> --map a.tif,b.tif --dem <dem> \
        --out ../zips/candidate_metrics/data/tiles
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


def win_dict(w):
    return dict(gsd=float(w.gsd), width=int(w.width), height=int(w.height), col0=float(w.col0), row0=float(w.row0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--dem", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--wide-m", type=float, default=250.0)
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()

    from ppt.maps.geo import LocalFrame
    from ppt.photo.rectify import footprint_window, rectify
    from ppt.scoring import ps_sigma
    from ppt.search.locate import Locator
    from ppt.search.pipeline import reference_window

    pred = pd.read_csv(a.pred)
    meta = pd.read_csv(a.meta)
    rg = "relgap_stat" if "relgap_stat" in pred else "reject_stat"
    df = meta.merge(pred[["filename", "cands", "coarse_gsd", rg, "status"]].rename(columns={rg: "relgap",
                                                                                            "status": "run_status"}),
                    on="filename")
    if a.n:
        df = df.head(a.n)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    loc = Locator(a.map.split(","), dem_dir=a.dem or None, area_radius_m=5000, topk=4, edge_ksize=5,
                  reject_rule="relgap", height_temps_c=())
    t_all = time.perf_counter()
    for k, m in enumerate(df.to_dict("records")):
        dst = out / (Path(m["filename"]).stem + ".npz")
        if dst.exists():
            continue
        t0 = time.perf_counter()
        img = cv2.imread(str(Path(a.images) / m["filename"]), cv2.IMREAD_UNCHANGED)
        fr = LocalFrame(float(m["lat_sc"]), float(m["lon_sc"]), loc.map.crs)
        frame_fn, _ = loc._frame_fn(img, m, fr)
        sampler = lambda w: loc.map.sample_window(fr, w)  # noqa: E731
        tne = fr.latlon_to_ne(np.array([m["lat_gtruth"]]), np.array([m["lon_gtruth"]])).reshape(2)
        cg = float(m["coarse_gsd"]) if np.isfinite(m["coarse_gsd"]) else 5.0
        fine_m = max(60.0, 3 * cg + 30.0)                       # area_fine's precise-check window
        cands = json.loads(m["cands"].replace("Infinity", "1e309").replace("NaN", "null"))[:4]
        arrays, cmeta = {}, []
        for ci, c in enumerate(cands):
            cne = fr.latlon_to_ne(np.array([c[0]]), np.array([c[1]])).reshape(2)
            Fc = frame_fn(cne)
            info = dict(cand=ci, coarse=c[2], fine_logged=c[3], crop_logged=c[4],
                        cand_ne=[float(cne[0]), float(cne[1])], cand_dist_m=float(np.hypot(*(cne - tne))),
                        h=float(Fc.h), ok=bool(np.isfinite(Fc.h) and Fc.h >= 20.0))
            if info["ok"]:
                gsd = Fc.h / Fc.cam.fx
                R = Fc.adapter.R_nc(*Fc.att)
                win = footprint_window(Fc.cam, R, Fc.h, gsd, 60.0)
                q, qm = rectify(Fc.img, Fc.cam, R, Fc.h, win, 60.0)
                qm &= (q > 0) if q.ndim == 2 else (q.max(-1) > 0)
                rw = reference_window(Fc, tuple(cne), gsd, fine_m, 60.0)
                ref, rv = sampler(rw)
                ww = reference_window(Fc, tuple(cne), gsd, a.wide_m, 60.0)
                wide, wv = sampler(ww)
                arrays.update({f"c{ci}_q": q, f"c{ci}_qmask": qm, f"c{ci}_ref": ref, f"c{ci}_ref_valid": rv,
                               f"c{ci}_wide": wide, f"c{ci}_wide_valid": wv})
                info.update(gsd=float(gsd), uav_px=[float(v) for v in win.origin_px], ref_win=win_dict(rw),
                            wide_win=win_dict(ww), sigma_m=float(ps_sigma(float(m["alt"]), float(m["cam_fx"]))))
            cmeta.append(info)
        fmeta = dict(filename=m["filename"], alt=float(m["alt"]), cam_fx=float(m["cam_fx"]),
                     truth_ne=[float(tne[0]), float(tne[1])], fine_m=fine_m, wide_m=a.wide_m, coarse_gsd=cg,
                     relgap=float(m["relgap"]), run_status=m["run_status"],
                     sigma_m=float(ps_sigma(float(m["alt"]), float(m["cam_fx"]))), search_radius_m=5000.0,
                     cands=cmeta)
        np.savez_compressed(dst, meta=np.array(json.dumps(fmeta)), **arrays)
        print(f"  {k + 1}/{len(df)} {m['filename'][:6]}: {time.perf_counter() - t0:.1f} s", flush=True)
    print(f"done in {(time.perf_counter() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
