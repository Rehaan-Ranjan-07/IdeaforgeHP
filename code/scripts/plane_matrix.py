"""2x2 frequency matrices (right/wrong x refused/answered) for: the old relgap rule, the COARSE-only D 2 PCs + relgap plane and
the FINE D 2 PCs + relgap plane. Same layout as the rejection-rule matrices (right = <= 2 sigma, wrong = > 8 sigma, 2-8 sigma
frames not in the matrix; orange outline = the two cost cells).

    python scripts/plane_matrix.py [--out reports/plane_matrix.png]

Planes are fitted on Rajasthan 182 only. Rajasthan 182 panel: leave-one-frame-out decisions (threshold t = best points on those
LOO probabilities). Changsha (< 1700 m): the plane fitted on all of Rajasthan 182, applied unchanged. Third panel: Rajasthan
500-2000 m = the 182 (LOO) + the 108 frames at 500-800 m (plane fitted on the 182; frames without 9-direction data use the old rule).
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

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0]); ap.add_argument("--out", default="reports/plane_matrix.png"); a = ap.parse_args()
f1, fc, f8 = R.build(R.FIT), R.build("Changsha 360"), pooled_108()
dsets = {"coarse": (vectors_c(pd.read_csv("runs/direction9/rajasthan_dir9c.csv"), f1), vectors_c(pd.read_csv("runs/direction9/changsha_dir9c.csv"), fc), vectors_c(pd.read_csv("runs/direction9/rajasthan108_dir9c.csv"), f8)),
         "fine": (vectors(pd.read_csv("runs/direction9/rajasthan_dir9.csv"), f1)["D"], vectors(pd.read_csv("runs/direction9/changsha_dir9.csv"), fc)["D"], vectors(pd.read_csv("runs/direction9/rajasthan108_dir9.csv"), f8)["D"])}
o = f1.outcome.values; y = (o == "right").astype(float); fit = o != "between"; N1 = len(f1); p1 = f1.points_all.values
E1, Ec, E8 = f1[["relgap"]].values, fc[["relgap"]].values, f8[["relgap"]].values
old1, oldc, old8 = f1.relgap.values > 0.227, ~fc.refused.values, f8.relgap.values > 0.227
dec = {"old rule: relgap <= 0.227": (old1, oldc, old8)}
for name, (V1, Vc, V8) in dsets.items():
    P = np.zeros(N1)
    for i in range(N1):
        tr = fit.copy(); tr[i] = False
        P[i] = fit_predict(V1, y, tr, 2, E1, V1[i:i + 1], E1[i:i + 1])[0][0]
    t = max((np.where(P >= t, p1, 0).sum(), t) for t in np.unique(P))[1]
    Pc, _, _ = fit_predict(V1, y, fit, 2, E1, Vc, Ec); P8, _, _ = fit_predict(V1, y, fit, 2, E1, V8, E8)
    dec[f"{name} D 2 PCs + relgap (t = {t:.2f})"] = (P >= t, np.where(np.isfinite(Pc), Pc >= t, oldc), np.where(np.isfinite(P8), P8 >= t, old8))
frames = {"Rajasthan 182 (800-2000 m)": f1, "Changsha 240 (< 1700 m)": fc}
col_titles = ["Rajasthan 182 (leave-one-out)", "Changsha 240 (<1700 m)", "Rajasthan 290 (500-2000 m)"]
def cell(ax, r, c, n, tot, shade):
    ax.add_patch(plt.Rectangle((c, 1 - r), 1, 1, fc=plt.cm.Blues(shade), ec="#e8602c" if (r, c) in ((0, 0), (1, 1)) else "white", lw=2.5))
    dark = shade > .55
    ax.text(c + .5, 1 - r + .58, str(n), ha="center", va="center", fontsize=20, fontweight="bold", color="white" if dark else "black")
    ax.text(c + .5, 1 - r + .22, f"{100 * n / tot:.0f}% of row" if tot else "", ha="center", va="center", fontsize=9, color="white" if dark else "#444")
def draw(ax, outcome, ans, pts, title):
    rt, wr = outcome == "right", outcome == "wrong"
    M = np.array([[(rt & ~ans).sum(), (rt & ans).sum()], [(wr & ~ans).sum(), (wr & ans).sum()]]); tot = M.sum(1)
    for r in (0, 1):
        for c in (0, 1):
            cell(ax, r, c, int(M[r, c]), tot[r], .08 + .85 * M[r, c] / max(M.max(), 1) if M[r, c] else .04)
    ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.axis("off"); ax.set_title(title, fontsize=9.5, loc="left", fontweight="bold")
    ax.text(.5, -.08, "refused (flagged)", ha="center", fontsize=9); ax.text(1.5, -.08, "answered", ha="center", fontsize=9)
    ax.text(-.04, 1.5, "right one wins\n(<= 2 sigma)", ha="right", va="center", fontsize=9); ax.text(-.04, .5, "right one loses\n(> 8 sigma)", ha="right", va="center", fontsize=9)
    return M
fig, axs = plt.subplots(len(dec), 3, figsize=(17, 4.6 * len(dec)))
for r, (rule, (a1, ac, a8)) in enumerate(dec.items()):
    sets = [(o, a1, p1, N1), (fc.outcome.values, ac, fc.points_all.values, len(fc)),
            (np.r_[o, f8.outcome.values], np.r_[a1, a8], np.r_[p1, f8.points_all.values], N1 + len(f8))]
    for c, (oc, aa, pp, n) in enumerate(sets):
        sc = pp[aa].sum() / (10 * n)
        M = draw(axs[r, c], oc, aa, pp, f"{rule}\n{col_titles[c]} | score {sc:.3f} ({pp[aa].sum():.0f} pts)")
        if c == 0: print(f"{rule:55s} | Rajasthan 182: right refused {M[0,0]}, wrong answered {M[1,1]}, score {sc:.3f}")
        else: print(f"{'':55s} | {col_titles[c][:28]:28s}: right refused {M[0,0]}, wrong refused {M[1,0]}, wrong answered {M[1,1]}, score {sc:.3f}")
fig.text(.01, .004, "Orange outline = cost cells (right answers refused, wrong answers that still get through). Frames at 2-8 sigma are not in the matrix. Planes fitted on Rajasthan 182 only.", fontsize=8)
fig.tight_layout(rect=(0, .015, 1, 1)); Path(a.out).parent.mkdir(parents=True, exist_ok=True); fig.savefig(a.out, dpi=110); print("wrote", a.out)
