"""Score a run against the truth (the only place truth is read): PS points, errors, recall after each stage,
where time goes, and the same split by altitude.

    python -m pipeline.score --run results/run1 --meta below1000_metadata.csv --map BAND.tif
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from prep.config import PrepConfig, b_import
from prep.tiles import SatMap, to_map_xy

BANDS = ((0, 250), (250, 500), (500, 750), (750, 1000), (1000, 2100))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--map", required=True)
    a = ap.parse_args()
    b_import(PrepConfig())
    from ppt.scoring import accuracy_score, ps_points, ps_sigma
    run = Path(a.run)
    pr = pd.read_csv(run / "predictions.csv").drop_duplicates("filename", keep="last")
    meta = pd.read_csv(a.meta)
    d = pr.merge(meta[["filename", "alt", "cam_fx", "lat_gtruth", "lon_gtruth"]], on="filename", how="left")
    sm = SatMap(a.map.split(","))
    txy = to_map_xy(sm, d.lat_gtruth, d.lon_gtruth)
    d["sigma"] = ps_sigma(d.alt, d.cam_fx)
    est = to_map_xy(sm, d.lat.fillna(0), d.lon.fillna(0))
    d["err_m"] = np.where(d.status == "ok", np.hypot(*(est - txy).T), np.nan)
    if "est_lat" in d:                                   # the winner's position even when refused
        e2 = to_map_xy(sm, d.est_lat.fillna(0), d.est_lon.fillna(0))
        d["err_any_m"] = np.where(d.est_lat.notna(), np.hypot(*(e2 - txy).T), np.nan)
    d["points"] = ps_points(d.err_m, d.sigma)
    # recall after each stage: is the true crop centre (truth + offset) within one tile step of any candidate?
    C = {json.loads(l)["filename"]: json.loads(l) for l in open(run / "candidates.jsonl")}
    rec = {s: [] for s in ("sq", "vote", "cfog", "fine")}
    for i, r in d.iterrows():
        c = C.get(r.filename)
        if not c or c.get("off_e") is None:
            for s in rec:
                rec[s].append(np.nan)
            continue
        tc = txy[i] + np.array([c["off_e"], c["off_n"]])
        lim = max(0.4 * c["size_m"], 50.0)
        for s in rec:
            pts = np.array([x[:2] for x in c.get(s, [])], float).reshape(-1, 2)
            rec[s].append(float(len(pts) > 0 and (np.hypot(*(pts - tc).T) <= lim).any()))
    for s in rec:
        d[f"in_{s}"] = rec[s]

    def summ(g):
        ans = g.status == "ok"
        e = g.err_m[ans]
        return dict(frames=len(g), answered=round(float(ans.mean()), 3),
                    ps_accuracy=round(accuracy_score(g.points), 3),
                    within_1sigma=round(float((g.err_m <= g.sigma).sum() / max(len(g), 1)), 3),
                    wrong_over_8sigma=int((g.err_m > 8 * g.sigma).sum()),
                    median_err_answered_m=round(float(e.median()), 1) if len(e) else None,
                    winner_within_1sigma_if_always_answering=round(float((g.get("err_any_m", g.err_m) <= g.sigma).mean()), 3),
                    recall=dict(**{s: round(float(np.nanmean(g[f"in_{s}"])), 3) for s in rec}),
                    seconds_median={c[2:]: round(float(g[c].median()), 2) for c in g.columns if c.startswith("t_")}
                    | dict(total=round(float(g.total_s.median()), 2) if "total_s" in g else None))

    s = dict(all=summ(d), by_altitude={f"{lo}-{hi} m": summ(g) for lo, hi in BANDS
                                       for g in [d[(d.alt >= lo) & (d.alt < hi)]] if len(g)},
             refusal_reasons=d.reason.value_counts().to_dict() if "reason" in d else {})
    (run / "score.json").write_text(json.dumps(s, indent=1, default=float))
    d.to_csv(run / "scored.csv", index=False)
    json.dump(s, sys.stdout, indent=1, default=float)


if __name__ == "__main__":
    main()
