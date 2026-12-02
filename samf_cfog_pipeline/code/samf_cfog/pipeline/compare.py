"""Before / after table for the variants run by pipeline.variants: per height band and variant, the problem statement's
points, how many frames landed in each sigma bin, how often the truth is in the place lists, and the time.

    python -m pipeline.compare --root <out-root> --meta meta.csv --map A.tif,B.tif --name dahisar

Writes <root>/comparison.csv (long format) and <root>/comparison.md and prints the tables. Truth is read here only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = ((0, 150), (150, 250), (250, 350), (350, 500), (500, 750), (750, 1000))
ORDER = ["default", "blocks_wide", "blocks_wide_fit", "blocks_wide_pool2", "d1", "configa", "d1_configa", "final"]


def load_run(run, meta, smap, to_map_xy, ps_sigma, ps_points):
    """One variant's frames with error, sigma, points and 'truth in the place list' flags."""
    pr = pd.read_csv(Path(run) / "predictions.csv").drop_duplicates("filename", keep="last")
    d = pr.merge(meta[["filename", "alt", "cam_fx", "lat_gtruth", "lon_gtruth"]], on="filename", how="left")
    txy = to_map_xy(smap, d.lat_gtruth, d.lon_gtruth)
    d["sigma"] = ps_sigma(d.alt, d.cam_fx)
    est = to_map_xy(smap, d.lat.fillna(0), d.lon.fillna(0))
    d["err_m"] = np.where(d.status == "ok", np.hypot(*(est - txy).T), np.nan)
    d["points"] = ps_points(d.err_m, d.sigma)
    d["tx"], d["ty"] = txy[:, 0], txy[:, 1]
    C = {}
    for line in open(Path(run) / "candidates.jsonl"):
        c = json.loads(line)
        C[c["filename"]] = c
    for s in ("sq", "cfog"):
        vals = []
        for i, r in d.iterrows():
            c = C.get(r.filename)
            if not c or c.get("off_e") is None:
                vals.append(np.nan)
                continue
            tc = txy[i] + np.array([c["off_e"], c["off_n"]])
            lim = max(0.4 * c["size_m"], 50.0)
            pts = np.array([x[:2] for x in c.get(s, [])], float).reshape(-1, 2)
            vals.append(float(len(pts) > 0 and (np.hypot(*(pts - tc).T) <= lim).any()))
        d[f"in_{s}"] = vals
    return d


def stats(g, base):
    """One row: g = the variant's frames of this band, base = the baseline's points for the same frames."""
    n = len(g)
    ans = g.status == "ok"
    x = (g.err_m / g.sigma).where(ans)
    pts = g.points
    row = dict(frames=n,
               ps_accuracy=round(float(pts.sum() / (10.0 * n)), 3) if n else np.nan,
               points=int(pts.sum()),
               s1_plus10=int((x <= 1).sum()), s2_plus6=int(((x > 1) & (x <= 2)).sum()), s4_plus3=int(((x > 2) & (x <= 4)).sum()),
               s8_zero=int(((x > 4) & (x <= 8)).sum()), over8_minus20=int((x > 8).sum()), no_match=int((~ans).sum()),
               answered_pct=round(100.0 * float(ans.mean()), 1) if n else np.nan,
               truth_in_search=round(float(np.nanmean(g.in_sq)), 3) if n else np.nan,
               truth_in_places=round(float(np.nanmean(g.in_cfog)), 3) if n else np.nan,
               median_s=round(float(g.total_s.median()), 2) if n else np.nan,
               p90_s=round(float(g.total_s.quantile(0.9)), 2) if n else np.nan,
               search_s=round(float(g.t_search.median()), 2) if n else np.nan,
               checks=round(float(g.n_checked.mean()), 1) if n else np.nan)
    if base is not None:
        dp = (pts.values - base.values)
        row.update(vs_base=round(float(pts.sum() - base.sum()) / (10.0 * n), 3) if n else np.nan,
                   better=int((dp > 0).sum()), worse=int((dp < 0).sum()))
    return row


def table(runs, base_name="base"):
    """runs: {variant: DataFrame of its frames}. Only frames present in every variant are compared."""
    common = set.intersection(*[set(d.filename) for d in runs.values()])
    runs = {v: d[d.filename.isin(common)].sort_values("filename").reset_index(drop=True) for v, d in runs.items()}
    base = runs.get(base_name)
    rows = []
    for lo, hi in list(BANDS) + [(0, 10 ** 6)]:
        label = "all" if hi == 10 ** 6 else f"{lo}-{hi} m"
        for v in sorted(runs, key=lambda v: ORDER.index(v) if v in ORDER else 99):
            g = runs[v][(runs[v].alt >= lo) & (runs[v].alt < hi)]
            if not len(g):
                continue
            b = base[(base.alt >= lo) & (base.alt < hi)].points if base is not None else None
            rows.append(dict(band=label, variant=v, **stats(g, b)))
    return pd.DataFrame(rows), len(common)


def to_md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r.values) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    from prep.config import PrepConfig, b_import
    from prep.tiles import SatMap, to_map_xy
    b_import(PrepConfig())
    from ppt.scoring import ps_points, ps_sigma
    smap = SatMap(a.map.split(","))
    meta = pd.read_csv(a.meta)
    root = Path(a.root)
    runs = {}
    for v in ORDER:
        if (root / v / "predictions.csv").exists() and (root / v / "candidates.jsonl").exists():
            runs[v] = load_run(root / v, meta, smap, to_map_xy, ps_sigma, ps_points)
            print(f"{v}: {len(runs[v])} frames")
    if not runs:
        raise SystemExit("no finished variant found in " + str(root))
    df, n = table(runs, base_name="base" if "base" in runs else "__none__")      # no 'base': a single-run table without vs_base
    df.insert(0, "dataset", a.name)
    df.to_csv(root / "comparison.csv", index=False)
    (root / "comparison.md").write_text(f"# {a.name}: {n} frames in every variant\n\n" + to_md(df) + "\n", encoding="utf-8")
    print(f"\n{a.name}: {n} frames compared (those finished in every variant)")
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for band, g in df.groupby("band", sort=False):
        print(f"\n--- {a.name}, height {band} ---")
        print(g.drop(columns=["dataset", "band"]).to_string(index=False))


if __name__ == "__main__":
    main()
