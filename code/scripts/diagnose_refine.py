"""Does the tilt refinement fix the per-flight camera tilt bias? Replays the winner's precise check + refinement at the
pipeline's answer and logs what the refinement saw, estimated and decided.

    python scripts/diagnose_refine.py --images <dir> --meta <csv> --pred <pred.csv> --map a.tif,b.tif [--dem <dir>]
                                      [--only @frames.txt] --out refine.csv

Per frame: est before refinement (ppt), after (as the pipeline: accepted only if dev <= 4 deg and rms < 0.7 x rms with the
metadata tilt), and the refinement's own fit even when it was not accepted; n_blocks, tilt change (deg), rms with / without
the change. Errors against lat_gtruth / lon_gtruth (diagnosis only)."""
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

from ppt.maps.geo import LocalFrame  # noqa: E402
from ppt.photo.refine import refine_pose  # noqa: E402
from ppt.scoring import ps_sigma  # noqa: E402
from ppt.search.area import ROTATIONS_WIDE, features  # noqa: E402
from ppt.search.locate import Locator  # noqa: E402
from ppt.search.pipeline import localize_dense  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("images", "meta", "pred", "map", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--dem", default="")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    loc = Locator(a.map.split(","), dem_dir=a.dem or None, area_radius_m=5000.0, topk=4, area_pool=2)
    meta = pd.read_csv(a.meta).set_index("filename", drop=False)
    pred = pd.read_csv(a.pred)
    if a.only:
        names = Path(a.only[1:]).read_text().split() if a.only.startswith("@") else a.only.split(",")
        pred = pred[pred.filename.isin(set(names))]
    rows, t0 = [], time.perf_counter()
    for k, (_, p) in enumerate(pred.iterrows()):
        if not np.isfinite(p.lat_answer):
            continue
        img = cv2.imread(str(Path(a.images) / p.filename), cv2.IMREAD_UNCHANGED)
        m = meta.loc[p.filename].to_dict()
        fr = LocalFrame(float(m["lat_sc"]), float(m["lon_sc"]), loc.map.crs)
        hfn = loc.height_fn(m, fr)
        F_raw = loc.frame_from_meta(img, m, ground=None)[0]
        sampler = lambda w, fr=fr: loc.map.sample_window(fr, w)  # noqa: E731
        ane = np.asarray(fr.latlon_to_ne(p.lat_answer, p.lon_answer), float).reshape(-1)[:2] + loc.off
        tne = np.asarray(fr.latlon_to_ne(m["lat_gtruth"], m["lon_gtruth"]), float).reshape(-1)[:2] + loc.off
        F = replace(F_raw, h=float(hfn(ane.reshape(1, 2))[0])) if hfn is not None else F_raw
        fine_m = max(60.0, 3 * float(p.coarse_gsd) + 30.0)
        gzf = loc.ground_z_fn(fr)
        d = localize_dense(F, sampler, tuple(ane), F.h / F.cam.fx, search_m=fine_m, max_off_nadir_deg=loc.mo,
                           rotations=ROTATIONS_WIDE, scales=(1.0,), feat=features, try_search="c2f", refine=True,
                           ground_z_fn=gzf)
        if not d.get("success"):
            continue
        sig = float(ps_sigma(m["alt"], m["cam_fx"]))
        pre = np.array([d.get("est_ppt_n", d["est_n"]), d.get("est_ppt_e", d["est_e"])])
        post = np.array([d["est_n"], d["est_e"]])
        row = dict(filename=p.filename, alt=m["alt"], yaw=m["yaw"], h=F.h, n_blocks=d.get("n_blocks", 0),
                   refined=bool(d.get("refined", False)), refine_dev_deg=d.get("refine_dev_deg", np.nan),
                   rms=d.get("refine_rms_px", np.nan), rms_fixed=d.get("refine_rms_fixed_px", np.nan),
                   err_pre_s=float(np.hypot(*(pre - tne))) / sig, err_post_s=float(np.hypot(*(post - tne))) / sig,
                   pre_dn=pre[0] - tne[0], pre_de=pre[1] - tne[1])
        src, gne = d.get("corr_src_px"), d.get("corr_ground_ne")
        if src is not None and len(src) >= 6:   # the refinement's own fit, whatever the acceptance test says
            gz = gzf(gne, tuple(pre)) if gzf is not None else None
            r = refine_pose(src, gne, F.cam, F.adapter.R_nc(*F.att), tuple(pre), F.h, ground_z=gz, prior_deg=3.0)
            if r:
                row.update(fit_ok=bool(r["ok"]), fit_dangles=list(np.round(r["d_angles_deg"], 3)),
                           err_fit_s=float(np.hypot(r["ne"][0] - tne[0], r["ne"][1] - tne[1])) / sig,
                           fit_dn=r["ne"][0] - pre[0], fit_de=r["ne"][1] - pre[1])
        rows.append(row)
        if (k + 1) % 10 == 0:
            print(f"  {k + 1}/{len(pred)} ({time.perf_counter() - t0:.0f} s)", flush=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out, len(rows))


if __name__ == "__main__":
    main()
