"""Recall@K of the coarse search: % of frames whose true place is among the K best coarse candidates.

    python scripts/recall_topk.py [--out-dir reports]

Reads the logged coarse candidates (`cands` column: [lat, lon, coarse score, fine score, crop m], coarse order) of
base CFOG (Sobel 3x3) and sobel5 (this pipeline's coarse stage), 16 candidates each, on Rajasthan 182 and Changsha 360.
A candidate "contains the right place" when it lies within 8 sigma (default, the pipeline's wrong/not-wrong line) or
within 2 sigma of the truth, sigma = sqrt(8^2 + (3 max(alt,100)/fx)^2) m.
Top-K of this pipeline = the first K entries of the sobel5 coarse list (the pipeline keeps max(K,2) = 4 of them).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ppt.scoring import error_m, ps_sigma  # noqa: E402

KS = [1, 2, 4, 8, 16]
R = ROOT / "runs"
FAR = R / "rajasthan_182_far_runs" / "far_r5k_800_2000_live"
SETS = {
    "Rajasthan 182": dict(meta=ROOT / "test_sets/rajasthan_182_frames_800_2000m.csv",
                          base=FAR / "pred_base.csv", sobel5=FAR / "pred_sobel5.csv",
                          this=R / "rajasthan_182_this_folder/pred.csv"),
    "Changsha 360": dict(meta=ROOT / "test_sets/changsha_360_disc5km.csv",
                         base=R / "changsha_360/runs/base/pred_area360.csv",
                         sobel5=R / "changsha_360/runs/sobel5/pred_area360.csv",
                         this=None),
}


def cands(s):
    try:
        c = np.asarray(json.loads(s.replace("Infinity", "1e9")), float).reshape(-1, 5)
    except (AttributeError, ValueError):
        return np.zeros((0, 5))
    return c


def rank_of_truth(pred, meta, mult):
    """Per frame: rank (1-based) of the first coarse candidate within `mult` sigma of truth; inf if none."""
    d = meta[["filename", "lat_gtruth", "lon_gtruth", "alt", "cam_fx"]].merge(pred[["filename", "cands"]], on="filename")
    out = []
    for r in d.itertuples():
        c = cands(r.cands)
        sig = ps_sigma(np.array([r.alt]), np.array([r.cam_fx]))[0]
        if len(c) == 0:
            out.append(np.inf)
            continue
        e = error_m(c[:, 0], c[:, 1], np.full(len(c), r.lat_gtruth), np.full(len(c), r.lon_gtruth))
        hit = np.where(e <= mult * sig)[0]
        out.append(hit[0] + 1 if len(hit) else np.inf)
    return pd.Series(out, index=d.filename)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "reports"))
    a = ap.parse_args()
    rows = []
    for name, s in SETS.items():
        meta = pd.read_csv(s["meta"])
        for mult in (8, 2):
            for var in ("base", "sobel5"):
                rk = rank_of_truth(pd.read_csv(s[var]), meta, mult)
                for K in KS:
                    rows.append(dict(data=name, within=f"{mult} sigma", variant=var, K=K, frames=len(rk),
                                     hits=int((rk <= K).sum()), pct=100 * (rk <= K).mean()))
            if s["this"] is not None and mult == 8:    # consistency check: the pipeline's own 4-candidate log
                rk = rank_of_truth(pd.read_csv(s["this"]), meta, mult)
                for K in (1, 2, 4):
                    rows.append(dict(data=name, within="8 sigma", variant="this_folder_run(4 cands)", K=K,
                                     frames=len(rk), hits=int((rk <= K).sum()), pct=100 * (rk <= K).mean()))
    df = pd.DataFrame(rows)
    out = Path(a.out_dir)
    out.mkdir(exist_ok=True)
    df.to_csv(out / "recall_topk_changsha_rajasthan.csv", index=False)
    for (name, w), g in df[df.variant.isin(["base", "sobel5"])].groupby(["data", "within"], sort=False):
        t = g.pivot(index="variant", columns="K", values="pct").round(1)
        n = g.frames.iloc[0]
        print(f"\n{name} ({n} frames), true place within {w} of a top-K coarse candidate (% of frames)")
        print(t.loc[["base", "sobel5"]].to_string())
    print("\nconsistency, this_folder run (4 cands) vs sobel5 16-cand log, 8 sigma:")
    print(df[df.variant.str.startswith("this") | ((df.variant == "sobel5") & (df.within == "8 sigma") & df.K.isin([1, 2, 4]))]
          .pivot_table(index=["data", "variant"], columns="K", values="hits").to_string())


if __name__ == "__main__":
    main()
