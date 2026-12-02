"""Offline replay of a PRE-REGISTERED alternative evidence statistic on a finished run of the variant `blocks_wide_fit`.
Stand-alone: numpy, pandas, scipy only (no repository, no GPU).

    python fisher_replay.py --run <run dir with predictions.csv + candidates.jsonl> --meta <moved csv> --name pokaran --out <dir>

RULE (written before looking at any result of it)
  Current   : k of the n used blocks land within tol of the whole-frame shift; sig_bin = -log10 BinomialTail(k; n, p0), p0 = pi tol^2 / A. Answer if sig_bin >= thr.
  Alternative (Fisher): every used block i has its own distance d_i (px) from the whole-frame shift. Under the SAME null (the block lands at a uniformly random
              one of its A placements) the chance of landing within d is p_i = min(1, pi d^2 / A), uniform on (0, 1) -> -2 sum ln p_i ~ chi-square(2 n).
              sig_F = -log10 P(chi2_{2n} >= -2 sum ln p_i). No tolerance. d_i is floored at 1 px (the existing 1 px floor of the tolerance; without a floor
              a block at distance 0 would give p = 0). Answer if sig_F >= thr, the SAME thr = log10(N / eps) the run used.
  Replay limits (stated in advance):
    * only the FINAL best place of each frame has per-block detail in the log. Both rules are applied to that place; its position (est_lat, est_lon) is the same
      for both. A rule that would have stopped at an EARLIER or DIFFERENT place in the live run cannot be replayed.
    * the log of `blocks_wide_fit` exists for the sites it was run on (Pokaran). Runs of `blocks_wide` log only (sig, n_agree, n_use, p0) per place, no distances.
    * the truth is read only to score; no number is chosen from the result (thr is the run's own).
Output: a table of both rules (answered / wrong / no match / points / ps_accuracy), the frames on which they disagree with their points, and the sig_F of right and wrong best places.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, chi2

LN10 = math.log(10.0)


def points(x):
    return np.where(x <= 1, 10.0, np.where(x <= 2, 6.0, np.where(x <= 4, 3.0, np.where(x <= 8, 0.0, -20.0))))


def sig_fisher(detail, best_shift, A, floor_px=1.0):
    n = len(detail)
    if n == 0:
        return 0.0
    dx, dy = best_shift
    d = np.array([math.hypot(b[2] - dx, b[3] - dy) for b in detail], float)
    p = np.minimum(1.0, math.pi * np.maximum(d, floor_px) ** 2 / max(A, 1.0))
    x = -2.0 * float(np.log(p).sum())
    return float(max(-chi2.logsf(x, 2 * n) / LN10, 0.0))


def sig_binomial(k, n, p0):
    return float(-binom.logsf(k - 1, n, p0) / LN10) if k > 0 else 0.0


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
    D = P.merge(M[["filename", "lat_gtruth", "lon_gtruth", "alt", "cam_fx"]], on="filename", how="left", suffixes=("", "_m"))
    rows = {}
    for line in open(run / "candidates.jsonl"):
        c = json.loads(line)
        bb = (c.get("blocks_best") or {})
        if bb.get("detail"):
            rows[c["filename"]] = bb
    D = D[D.filename.isin(rows)].copy()
    print(f"{a.name}: {len(P)} frames in the run, {len(D)} with per-block detail of the best place")
    if D.empty:
        raise SystemExit("no per-block detail: the run must be of the variant blocks_wide_fit")
    sf, sb, thr, sbl = [], [], [], []
    for f in D.filename:
        b = rows[f]
        sf.append(sig_fisher(b["detail"], b["best_shift"], b["A"]))
        sb.append(sig_binomial(b["n_agree"], b["n_use"], b["p0"]))
        sbl.append(float(b["sig"]))
        thr.append(float(b["thr"]))
    D["sig_F"], D["sig_bin"], D["sig_logged"], D["thr"] = sf, sb, sbl, thr
    print("sanity: recomputed binomial sig equals the logged sig on %d / %d frames; its decision equals the run's status on %d / %d" % (
        int((np.abs(D.sig_bin - D.sig_logged) < 1e-6).sum()), len(D), int(((D.sig_bin >= D.thr) == (D.status == "ok")).sum()), len(D)))
    D["sigma"] = np.sqrt(8.0 ** 2 + (3.0 * np.maximum(D.alt, 100.0) / D.cam_fx) ** 2)
    _, _, dist = G.inv(D.est_lon.values, D.est_lat.values, D.lon_gtruth.values, D.lat_gtruth.values)
    D["err_m"] = dist
    D["x"] = D.err_m / D.sigma
    D["pts_if_answered"] = points(D.x.values)
    D["ans_bin"] = D.sig_bin >= D.thr
    D["ans_F"] = D.sig_F >= D.thr
    D["pts_bin"] = np.where(D.ans_bin, D.pts_if_answered, 0.0)
    D["pts_F"] = np.where(D.ans_F, D.pts_if_answered, 0.0)
    D.to_csv(out / f"fisher_replay_frames_{a.name}.csv", index=False)

    pd.set_option("display.width", 220, "display.max_columns", 30)
    n = len(D)

    def row(name, ans, pts):
        return dict(rule=name, frames=n, answered=int(ans.sum()), wrong=int((ans & (D.x > 8)).sum()), no_match=int((~ans).sum()),
                    points=int(pts.sum()), ps_accuracy=round(float(pts.sum() / (10.0 * n)), 4),
                    plus10=int((ans & (D.x <= 1)).sum()), plus6=int((ans & (D.x > 1) & (D.x <= 2)).sum()), plus3=int((ans & (D.x > 2) & (D.x <= 4)).sum()))
    T = pd.DataFrame([row("binomial (current)", D.ans_bin, D.pts_bin), row("Fisher", D.ans_F, D.pts_F)])
    print("\n=== both rules on the final best place of each frame (replay; same position) ===")
    print(T.to_string(index=False))
    T.to_csv(out / f"fisher_replay_{a.name}.csv", index=False)

    dis = D[D.ans_bin != D.ans_F]
    print(f"\n=== frames on which the rules disagree: {len(dis)} ===")
    if len(dis):
        print(dis[["filename", "sig_bin", "sig_F", "thr", "ans_bin", "ans_F", "x", "pts_if_answered"]].round(2).to_string(index=False))
    print("\nFisher answers where binomial refused:", int((D.ans_F & ~D.ans_bin).sum()), "(points if answered: %d)" % int(D[D.ans_F & ~D.ans_bin].pts_if_answered.sum()),
          "| Fisher refuses where binomial answered:", int((~D.ans_F & D.ans_bin).sum()), "(points lost: %d)" % int(D[~D.ans_F & D.ans_bin].pts_if_answered.sum()))

    right, wrong = D[D.x <= 8], D[D.x > 8]
    print(f"\nbest places that are right (<= 8 sigma): {len(right)}; wrong (> 8 sigma): {len(wrong)}")
    q = [0, 10, 25, 50, 75, 90, 100]
    print("sig_F   percentiles", q, "right:", np.round(np.percentile(right.sig_F, q), 2).tolist() if len(right) else "-")
    print("sig_F   percentiles", q, "wrong:", np.round(np.percentile(wrong.sig_F, q), 2).tolist() if len(wrong) else "-")
    print("sig_bin percentiles", q, "right:", np.round(np.percentile(right.sig_bin, q), 2).tolist() if len(right) else "-")
    print("sig_bin percentiles", q, "wrong:", np.round(np.percentile(wrong.sig_bin, q), 2).tolist() if len(wrong) else "-")
    print("\n(no threshold is chosen here: both rules use the run's own thr; the percentiles only show how the two statistics separate right from wrong best places)")


if __name__ == "__main__":
    main()
