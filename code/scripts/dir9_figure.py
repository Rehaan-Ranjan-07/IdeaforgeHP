"""Scatter of the first two PCA components of the 9-direction difference vector D (best vs runner-up, per direction),
fitted on Rajasthan only, for Rajasthan and Changsha, at stage 1 (all frames) and stage 2 (refused frames).

    python scripts/dir9_figure.py [--out reports/dir9_pca_scatter.png]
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
from dir9_plane import pca_fit, pca_tr, vectors  # noqa: E402
from refused_zone_plane import logreg, prob  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="reports/dir9_pca_scatter.png"); a = ap.parse_args()
fr, fc = R.build(R.FIT), R.build("Changsha 360")
Vr, Vc = vectors(pd.read_csv("runs/direction9/rajasthan_dir9.csv"), fr)["D"], vectors(pd.read_csv("runs/direction9/changsha_dir9.csv"), fc)["D"]
col = dict(right="#1a9850", between="#999999", wrong="#d73027"); mk = dict(right="o", between="s", wrong="x")
fig, axs = plt.subplots(2, 2, figsize=(12, 10))
for r, stage in enumerate((1, 2)):
    mr = np.ones(len(fr), bool) if stage == 1 else fr.refused.values
    fit = mr & (fr.outcome.values != "between")
    p = pca_fit(Vr[fit], 2)
    Zr = pca_tr(Vr, p); Zc = pca_tr(Vc, p)
    y = (fr.outcome.values[fit] == "right").astype(float)
    w = logreg((Zr[fit] - Zr[fit].mean(0)) / Zr[fit].std(0), y); mu, sd = Zr[fit].mean(0), Zr[fit].std(0)
    for c, (name, f, Z, m) in enumerate((("Rajasthan (fitted here)", fr, Zr, mr), ("Changsha < 1700 m (unseen)", fc, Zc, np.ones(len(fc), bool) if stage == 1 else fc.refused.values))):
        ax = axs[r, c]
        for oc in ("wrong", "between", "right"):
            q = m & (f.outcome.values == oc)
            ax.scatter(Z[q, 0], Z[q, 1], c=col[oc], marker=mk[oc], s=34, alpha=.8, label=f"{oc} ({q.sum()})", edgecolors="none" if oc == "wrong" else "k", linewidths=.6)
        # plane P(right) = 0.5 and 0.7 in this 2-D plane
        x0 = np.linspace(*ax.get_xlim(), 50)
        for pr, ls in ((0.5, ":"), (0.7, "--")):
            lg = np.log(pr / (1 - pr))
            y0 = mu[1] + sd[1] * ((lg - w[0] - w[1] * (x0 - mu[0]) / sd[0]) / w[2])
            ax.plot(x0, y0, "k" + ls, lw=1.3, label=f"P(right) = {pr}")
        ax.set_title(f"stage {stage}: {'all frames' if stage == 1 else 'refused frames'} - {name}", fontsize=10)
        ax.set_xlabel("PC1 of D"); ax.set_ylabel("PC2 of D"); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.suptitle("D = (c_best - c_runner-up)/fine score over the 9 directions, PCA and plane fitted on Rajasthan only", fontsize=11)
fig.tight_layout(); fig.savefig(a.out, dpi=120); print("wrote", a.out)
