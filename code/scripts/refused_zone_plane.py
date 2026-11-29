"""Plots of the refused-zone scores and a linear separating plane fitted on Rajasthan, applied unchanged to the others.

    python scripts/refused_zone_plane.py [--out reports/refused_zone_plane.png] [--p 0.7]

Zone = relgap <= 0.227. Classes: right (<=2 sigma) vs wrong (>8 sigma); in-between frames are drawn but not fitted.
Plane = L2 logistic regression on standardised scores (standardised with the Rajasthan zone's mean / std), fitted on
Rajasthan 182 (this pipeline) only. A refused frame is released (answered) when P(right) >= p (default 0.7: a wrong answer
costs 20 points, a right one wins 3-10).
"""
import argparse
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refused_zone_properties as R  # noqa: E402

FEATS = ["relgap", "rel14", "fine_margin", "neg_crop_sig", "z1"]
LABEL = dict(relgap="relgap (s1-s2)/s1", rel14="rel14 (s1-s4)/s1", fine_margin="fine margin (f1-max f2..4)/f1",
             neg_crop_sig="-crop spread / sigma", z1="z-score of s1 vs s2..s4")


def logreg(X, y, lam=1.0):
    def nll(w):
        z = X @ w[1:] + w[0]
        return np.sum(np.logaddexp(0, z) - y * z) + lam * np.sum(w[1:] ** 2)
    return minimize(nll, np.zeros(X.shape[1] + 1), method="L-BFGS-B").x


def prob(w, X):
    return 1 / (1 + np.exp(-(X @ w[1:] + w[0])))


def prep(f, cols, mu, sd):
    z = f[f.refused].reset_index(drop=True)
    X = (z[cols].values - mu) / sd
    return z, np.nan_to_num(X)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="reports/refused_zone_plane.png")
    ap.add_argument("--p", type=float, default=0.7)
    a = ap.parse_args()
    D = {n: R.build(n) for n in R.SETS}
    for f in D.values():
        f["neg_crop_sig"] = -np.log(f.crop_sig.clip(1e-3))
    fit = D[R.FIT]; zf = fit[fit.refused].reset_index(drop=True)
    mk = (zf.outcome != "between").values
    y = (zf.outcome == "right").values.astype(float)

    def loo_auc(cols):
        X0 = zf[cols].values; mu, sd = X0.mean(0), X0.std(0)
        X = (X0 - mu) / sd; idx = np.where(mk)[0]; sc = np.zeros(len(idx))
        for k, i in enumerate(idx):
            tr = idx[idx != i]
            sc[k] = X[i] @ logreg(X[tr], y[tr])[1:]
        return R.auc(sc[y[idx] == 1], sc[y[idx] == 0])
    pairs = sorted(((loo_auc(list(c)), c) for c in itertools.combinations(FEATS, 2)), reverse=True)
    print("Rajasthan leave-one-out AUC of the plane, every pair of scores:")
    for s, c in pairs:
        print(f"  {s:.3f}  {c[0]} + {c[1]}")
    trip = list(FEATS[:3])
    print(f"  {loo_auc(trip):.3f}  (3 scores) {trip}")

    results = {}
    for tag, cols in (("pair", list(pairs[0][1])), ("triple", trip)):
        X0 = zf[cols].values; mu, sd = X0.mean(0), X0.std(0)
        w = logreg(((X0 - mu) / sd)[mk], y[mk])
        results[tag] = (cols, mu, sd, w)
        print(f"\n{tag}: {cols}\n  weights (standardised) {np.round(w[1:], 2)}, bias {w[0]:.2f}")
        for n, f in D.items():
            z, X = prep(f, cols, mu, sd)
            m = prob(w, X) >= a.p
            c = R.counts(f, m)
            print(f"  {n:38s} release {c['rel']:3d}: right {c['R']:2d}/{c['zR']:2d}, between {c['B']:2d}, wrong {c['W']:2d}/{c['zW']:2d} -> gain {c['gain']:+.3f} (ceiling {c['ceil']:+.3f})")

    cols, mu, sd, w = results["pair"]
    fig, axs = plt.subplots(1, 4, figsize=(20, 5.2))
    col = dict(right="#1a9850", between="#999999", wrong="#d73027")
    for ax, (n, f) in zip(axs, D.items()):
        z = f[f.refused]
        for oc, mkr in (("wrong", "x"), ("between", "s"), ("right", "o")):
            q = z[z.outcome == oc]
            ax.scatter(q[cols[0]], q[cols[1]], c=col[oc], marker=mkr, s=38, alpha=.85, label=f"{oc} ({len(q)})", linewidths=1.2,
                       edgecolors="none" if mkr == "x" else "k")
        x0 = np.linspace(*ax.get_xlim(), 50)
        # P(right) = p  <=>  w0 + w1*(x-mu0)/sd0 + w2*(y-mu1)/sd1 = logit(p)
        lg = np.log(a.p / (1 - a.p))
        y0 = mu[1] + sd[1] * ((lg - w[0] - w[1] * (x0 - mu[0]) / sd[0]) / w[2])
        ax.plot(x0, y0, "k--", lw=1.6, label=f"plane P(right)={a.p}")
        ax.set_ylim(z[cols[1]].min() - .05 * abs(z[cols[1]].min()) - .1, z[cols[1]].max() + .1)
        ax.set_xlabel(LABEL[cols[0]]); ax.set_ylabel(LABEL[cols[1]]); ax.set_title(n, fontsize=10); ax.legend(fontsize=8)
        ax.grid(alpha=.3)
    fig.suptitle(f"Refused frames (relgap <= 0.227). Plane fitted on Rajasthan (left) only; dashed line = release side above/right", fontsize=11)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
