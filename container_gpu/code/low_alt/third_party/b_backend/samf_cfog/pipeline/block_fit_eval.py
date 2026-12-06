"""Offline test of the block-based position estimates (pipeline/block_fit.py) against the truth (the only place the truth is read).

Needs a run made with the variant `blocks_wide_fit` (candidates.jsonl has `blocks_best.fit` for the best place of every frame) and the moved-starts csv (truth + attitude).
For every ANSWERED frame the position of each estimator is the whole-frame answer moved by (estimator - whole) in map metres; its error, points and sigma band are compared:

  whole     the answer as it is
  median    median of the agreeing blocks' shifts
  affine    plane fit, used only where its own standard error is below the tolerance (ok), else the whole-frame answer      <- the PRIMARY candidate (decided in advance)
  sim       similarity fit (scale + turn about the drone pixel), guarded the same way
  affine_all / sim_all   the fits without the guard (where they exist)

Tables: all frames; by height band; by tilt (|pitch|,|roll| combined: 0-3, 3-6, 6-10, > 10 deg); how often each fit was available / used; paired better / worse than whole.

    python -m pipeline.block_fit_eval --run <run dir> --meta moved.csv --name site --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def points(x):
    return np.where(x <= 1, 10.0, np.where(x <= 2, 6.0, np.where(x <= 4, 3.0, np.where(x <= 8, 0.0, -20.0))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from pyproj import Geod
    G = Geod(ellps="WGS84")
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    P = pd.read_csv(run / "predictions.csv").drop_duplicates("filename", keep="last")
    M = pd.read_csv(a.meta)
    keep = ["filename", "lat_gtruth", "lon_gtruth", "alt", "cam_fx"] + [c for c in ("pitch", "roll", "yaw") if c in M.columns]
    D = P.merge(M[keep], on="filename", how="left", suffixes=("", "_m"))
    fit = {}
    for line in open(run / "candidates.jsonl"):
        c = json.loads(line)
        bb = c.get("blocks_best") or {}
        if bb.get("fit"):
            fit[c["filename"]] = bb["fit"]
    n_all = len(D)
    D = D[D.status == "ok"].copy()
    D["has_fit"] = D.filename.isin(fit)
    print(f"{a.name}: {n_all} frames, {len(D)} answered, {int(D.has_fit.sum())} with a logged fit")
    if not D.has_fit.any():
        raise SystemExit("no fit logged: run the variant blocks_wide_fit")
    D = D[D.has_fit].copy()
    D["sigma"] = np.sqrt(8.0 ** 2 + (3.0 * np.maximum(D.alt, 100.0) / D.cam_fx) ** 2)

    def moved(row, kind):
        f = fit[row.filename]
        w = f["whole"]
        if kind == "whole":
            return row.lat, row.lon, True
        if kind == "median":
            v = f.get("median")
            ok = v is not None
        else:
            base = kind.replace("_all", "")
            v = f.get(base)
            ok = v is not None and (kind.endswith("_all") or v["ok"])
            v = v["pos"] if v else None
        if not ok:
            return row.lat, row.lon, False
        de, dn = v[0] - w[0], v[1] - w[1]
        lon, lat, _ = G.fwd(row.lon, row.lat, float(np.degrees(np.arctan2(de, dn))), float(np.hypot(de, dn)))
        return lat, lon, True

    kinds = ["whole", "median", "affine", "sim", "affine_all", "sim_all"]
    for k in kinds:
        r = [moved(row, k) for row in D.itertuples()]
        D[f"lat_{k}"], D[f"lon_{k}"], D[f"used_{k}"] = [x[0] for x in r], [x[1] for x in r], [x[2] for x in r]
        _, _, dist = G.inv(D[f"lon_{k}"].values, D[f"lat_{k}"].values, D.lon_gtruth.values, D.lat_gtruth.values)
        D[f"err_{k}"] = dist
        D[f"pts_{k}"] = points(dist / D.sigma.values)
    if {"pitch", "roll"} <= set(D.columns):
        pit, rol = (D.pitch + 180) % 360 - 180, (D.roll + 180) % 360 - 180
        D["tilt"] = np.hypot(pit, rol)
    D["band"] = pd.cut(D.alt, [0, 150, 250, 350, 500, 1e9], labels=["0-150", "150-250", "250-350", "350-500", ">500"])
    D.to_csv(out / f"fit_eval_frames_{a.name}.csv", index=False)

    def row(g, k):
        x = g[f"err_{k}"] / g.sigma
        return dict(estimator=k, frames=len(g), used=int(g[f"used_{k}"].sum()), points=int(g[f"pts_{k}"].sum()),
                    vs_whole=int(g[f"pts_{k}"].sum() - g["pts_whole"].sum()), within1=round(float((x <= 1).mean()), 3),
                    wrong=int((x > 8).sum()), median_err_m=round(float(g[f"err_{k}"].median()), 2), mean_err_m=round(float(g[f"err_{k}"].mean()), 2),
                    better=int((g[f"pts_{k}"] > g["pts_whole"]).sum()), worse=int((g[f"pts_{k}"] < g["pts_whole"]).sum()))

    pd.set_option("display.width", 250, "display.max_columns", 40)
    tabs = []
    print(f"\n=== {a.name}: all answered frames (points of the answered frames; the refused frames score 0 in every column) ===")
    T = pd.DataFrame([row(D, k) for k in kinds])
    print(T.to_string(index=False))
    tabs.append(T.assign(group="all", site=a.name))
    for col, labels in (("band", None), ("tilt_bin", None)):
        if col == "tilt_bin":
            if "tilt" not in D.columns:
                continue
            D["tilt_bin"] = pd.cut(D.tilt, [-1, 3, 6, 10, 90], labels=["0-3", "3-6", "6-10", ">10"])
        for lab, g in D.groupby(col, observed=True):
            if not len(g):
                continue
            print(f"\n--- {a.name}, {col} {lab} ({len(g)} frames) ---")
            T = pd.DataFrame([row(g, k) for k in ("whole", "median", "affine", "sim")])
            print(T.to_string(index=False))
            tabs.append(T.assign(group=f"{col} {lab}", site=a.name))
    pd.concat(tabs).to_csv(out / f"fit_eval_{a.name}.csv", index=False)
    f = D.filename.map(fit)
    print("\navailability: frames with >= 1 agreeing block", int(f.map(lambda v: v["n_agree"] >= 1).sum()), "| affine (>= 4 agreeing)", int(f.map(lambda v: v.get("affine") is not None).sum()),
          "and ok", int(f.map(lambda v: bool(v.get("affine")) and v["affine"]["ok"]).sum()), "| sim (>= 3)", int(f.map(lambda v: v.get("sim") is not None).sum()),
          "and ok", int(f.map(lambda v: bool(v.get("sim")) and v["sim"]["ok"]).sum()))
    print("agreeing blocks per frame: median", float(f.map(lambda v: v["n_agree"]).median()), "| used blocks median", float(f.map(lambda v: v["n_use"]).median()))
    print("size of the correction (affine, guarded, where used): median %.2f m, p90 %.2f m" % tuple(np.nanpercentile(
        [np.hypot(*(np.array(v["affine"]["pos"]) - np.array(v["whole"]))) for v in f if v.get("affine") and v["affine"]["ok"]] or [np.nan], [50, 90])))


if __name__ == "__main__":
    main()
