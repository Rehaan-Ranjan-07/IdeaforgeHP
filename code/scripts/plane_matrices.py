"""3 x 3 grid of 2x2 matrices (right / wrong x refused / answered), styled like the rejection-rule report figure.

    python scripts/plane_matrices.py [--out reports/plane_matrices.png]

Rows (pipelines): rule rel. gap <= 0.227 | coarse PC2 plane | fine PC2 plane.
Columns (tests): Rajasthan 182 (800-2000 m) | Rajasthan 290 (500-2000 m = the 182 + 108 frames at 500-800 m) | Changsha 240 (< 1700 m).
PC2 plane = D (9 directions, top-2 coarse peaks) -> 2 PCs + rel. gap -> logistic, fitted on Rajasthan 182 only (leave-one-out
decisions there, the fitted plane applied unchanged elsewhere); answer when P(right) >= t, t = best leave-one-out points on
Rajasthan. Frames without 9-direction vectors fall back to the old rule. Right = <= 2 sigma, wrong = > 8 sigma.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refused_zone_properties as R  # noqa: E402
from dir9_plane import vectors  # noqa: E402
from dir9_validate import fit_predict  # noqa: E402
from dir9c_eval import pooled_108, vectors_c  # noqa: E402

BG, ORANGE, SIG, LE = "#fbfaf7", "#e8602c", "σ", "≤"


def draw(ax, outcome, refused):
    rt, wr = outcome == "right", outcome == "wrong"
    M = np.array([[(rt & refused).sum(), (rt & ~refused).sum()], [(wr & refused).sum(), (wr & ~refused).sum()]])
    for r in (0, 1):
        tot = max(M[r].sum(), 1)
        for c in (0, 1):
            share = M[r, c] / tot
            cost = (r, c) in ((0, 0), (1, 1))
            ax.add_patch(plt.Rectangle((c, 1 - r), 1, 1, fc=plt.cm.Blues(0.05 + 0.75 * share),
                                       ec=ORANGE if cost else "white", lw=2.2 if cost else 1.5, zorder=2 if cost else 1))
            dark = share > 0.55
            ax.text(c + .5, 1 - r + .55, f"{M[r, c]}", ha="center", va="center", fontsize=24, fontweight="bold",
                    color="white" if dark else "black", zorder=3)
            ax.text(c + .5, 1 - r + .2, f"{100 * share:.0f}% of row", ha="center", va="center", fontsize=9,
                    color="white" if dark else "#444", zorder=3)
    ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.axis("off"); ax.set_facecolor(BG)
    ax.text(.5, -.06, "refused (flagged)", ha="center", va="top", fontsize=10, color="#333")
    ax.text(1.5, -.06, "answered", ha="center", va="top", fontsize=10, color="#333")
    ax.text(-.03, 1.5, f"right one wins\n({LE} 2{SIG})", ha="right", va="center", fontsize=10, color="#333")
    ax.text(-.03, .5, f"right one loses\n(> 8{SIG})", ha="right", va="center", fontsize=10, color="#333")
    return M


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="reports/plane_matrices.png")
    a = ap.parse_args()
    f1, fc, f8 = R.build(R.FIT), R.build("Changsha 360"), pooled_108()
    D = "runs/direction9/"
    V = {"fine": tuple(vectors(pd.read_csv(D + n), f)["D"] for n, f in (("rajasthan_dir9.csv", f1), ("rajasthan108_dir9.csv", f8), ("changsha_dir9.csv", fc))),
         "coarse": tuple(vectors_c(pd.read_csv(D + n), f) for n, f in (("rajasthan_dir9c.csv", f1), ("rajasthan108_dir9c.csv", f8), ("changsha_dir9c.csv", fc)))}
    o = f1.outcome.values; y = (o == "right").astype(float); fit = o != "between"; p1 = f1.points_all.values; N1 = len(f1)
    E1, E8, Ec = f1[["relgap"]].values, f8[["relgap"]].values, fc[["relgap"]].values
    old = (f1.relgap.values > 0.227, f8.relgap.values > 0.227, fc.relgap.values > 0.227)
    pipes = {f"rule rel. gap {LE} 0.227": old}
    for name in ("coarse", "fine"):
        V1, V8, Vc = V[name]
        P = np.zeros(N1)
        for i in range(N1):
            tr = fit.copy(); tr[i] = False
            P[i] = fit_predict(V1, y, tr, 2, E1, V1[i:i + 1], E1[i:i + 1])[0][0]
        P = np.where(np.isfinite(P), P, -1)
        t = max((np.where(P >= t, p1, 0).sum(), t) for t in np.unique(P[P >= 0]))[1]
        P8, Pc = fit_predict(V1, y, fit, 2, E1, V8, E8)[0], fit_predict(V1, y, fit, 2, E1, Vc, Ec)[0]
        pipes[f"{name} PC2 plane"] = (np.where(P >= 0, P >= t, old[0]), np.where(np.isfinite(P8), P8 >= t, old[1]), np.where(np.isfinite(Pc), Pc >= t, old[2]))
    fig, axs = plt.subplots(3, 3, figsize=(16, 15), facecolor=BG)
    for r, (pn, (a1, a8, ac)) in enumerate(pipes.items()):
        tests = {"Rajasthan 182": (f1.outcome.values, f1.points_all.values, a1),
                 "Rajasthan 290 (500–2000 m)": (np.r_[f1.outcome.values, f8.outcome.values], np.r_[f1.points_all.values, f8.points_all.values], np.r_[a1, a8]),
                 "Changsha 240": (fc.outcome.values, fc.points_all.values, ac)}
        for c, (tn, (oc, pts, ans)) in enumerate(tests.items()):
            ax = axs[r, c]
            M = draw(ax, oc, ~ans)
            sc = pts[ans].sum() / (10 * len(pts))
            ax.text(0, 2.12, f"{tn}: {pn}", fontsize=12, fontweight="bold", ha="left", va="bottom")
            ax.text(0, 2.02, f"score {sc:.3f}  ({int(pts[ans].sum())} points of {10 * len(pts)})", fontsize=9, color="#555", ha="left", va="bottom")
            print(f"{pn:22s} {tn:30s} right {M[0, 0]:3d} refused / {M[0, 1]:3d} answered | wrong {M[1, 0]:3d} refused / {M[1, 1]:2d} answered | score {sc:.3f}")
    fig.text(.01, .008, f"Orange outline = cost cells (right answers refused, wrong answers that still get through). Frames at 2–8{SIG} or without an answer "
             "are not in the matrix. PC2 planes: 9-direction difference of the top-2 coarse peaks (2 PCs) + rel. gap, fitted on Rajasthan 182 only "
             "(leave-one-out there). Changsha 240 = its frames below 1700 m.", fontsize=9, color="#444", wrap=True)
    fig.subplots_adjust(left=.08, right=.98, top=.95, bottom=.06, wspace=.35, hspace=.45)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=110, facecolor=BG)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
