"""Geometry check of the new preprocessing chain against the current one, on a few frames, with no satellite map needed:
both flatten the same frame on the same ground grid; if the MaDCoW map is applied correctly the two orthos coincide
(shift well below a pixel), whatever the pixel values (denoised, MaDCoW-resampled, Wallis).

    python -m pipeline.prep_check --images <dir> --meta meta.csv --map A.tif,B.tif --config cfg.json [--n 8]

Prints per frame: tile size and valid share of both, the high-pass NCC of the two orthos, their shift (px, metres) and the
seconds of every stage of the new chain. 'PASS' when the median shift is under 0.5 px.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd


def _hp(x, m):
    import cv2
    v = x[m]
    lo, hi = np.percentile(v, [1, 99])
    y = np.clip((x.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1) * m
    return (cv2.GaussianBlur(y, (0, 0), 1.0) - cv2.GaussianBlur(y, (0, 0), 6.0)) * m


def main():
    import cv2
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--alt-max", type=float, default=1e9)
    a = ap.parse_args()
    from pathlib import Path
    from prep.config import PrepConfig
    from prep.tiles import SatMap
    from prep.uav import UavPrep
    from .settings import PipeConfig
    pc = PipeConfig.load(a.config)
    smap = SatMap(a.map.split(","))
    cfg0 = PrepConfig(out_px=pc.input_px, use_dem=False)
    cfg1 = PrepConfig(out_px=pc.input_px, use_dem=False, prep_mode="madcow", restormer_ckpt=pc.restormer_ckpt,
                      wallis=pc.wallis)
    p0, p1 = UavPrep(cfg0, smap.crs), UavPrep(cfg1, smap.crs)
    meta = pd.read_csv(a.meta)
    meta = meta[meta.alt < a.alt_max].sort_values("alt")
    sel = meta.iloc[np.linspace(0, len(meta) - 1, min(a.n, len(meta))).round().astype(int)]
    rows = []
    for r in sel.to_dict("records"):
        img = cv2.imread(str(Path(a.images) / r["filename"]), cv2.IMREAD_UNCHANGED)
        t = time.perf_counter(); o0 = p0(img, r); t0 = time.perf_counter() - t
        t = time.perf_counter(); o1 = p1(img, r); t1 = time.perf_counter() - t
        q0, m0, w0 = o0["_flat"]
        q1, m1, w1 = o1["_flat"]
        row = dict(file=r["filename"][:8], alt=round(r["alt"]), size_old=o0["size_m"], size_new=o1["size_m"],
                   valid_old=round(float(m0.mean()), 2), valid_new=round(float(m1.mean()), 2), old_s=round(t0, 2), new_s=round(t1, 2))
        row.update({(k if k.startswith("f_") else f"t_{k}"): round(v, 3) for k, v in o1["prep_t"].items() if isinstance(v, float)})
        if q0.shape == q1.shape:
            m = cv2.erode((m0 & m1).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            if m.sum() > 500:
                a0, a1 = _hp(q0, m), _hp(q1, m)
                ncc = float((a0 * a1)[m].sum() / (np.sqrt((a0[m] ** 2).sum() * (a1[m] ** 2).sum()) + 1e-9))
                win = cv2.createHanningWindow(a0.shape[::-1], cv2.CV_32F)
                (dx, dy), resp = cv2.phaseCorrelate(a0.astype(np.float32), a1.astype(np.float32), win)
                row.update(ncc=round(ncc, 3), shift_px=round(float(np.hypot(dx, dy)), 2), shift_m=round(float(np.hypot(dx, dy)) * o0["gsd"], 2))
        else:
            row["note"] = f"grid differs {q0.shape} vs {q1.shape}"
        rows.append(row)
    d = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(d.to_string(index=False))
    if "shift_px" in d:
        med = float(d.shift_px.median())
        print(f"\nmedian shift {med:.2f} px ({d.shift_m.median():.2f} m), median NCC {d.ncc.median():.3f}, "
              f"new chain {d.new_s.median():.2f} s vs old {d.old_s.median():.2f} s per frame (median)")
        print("PASS" if med < 0.5 else "CHECK: the two orthos do not coincide - do not run the full test before this is understood")


if __name__ == "__main__":
    main()
