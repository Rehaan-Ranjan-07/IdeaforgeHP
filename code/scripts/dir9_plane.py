"""PCA (2-3 parameters) of the 9-direction scores + a separating plane, tested at stage 1 (all frames) and stage 2 (refused zone).

    python scripts/dir9_plane.py [--dir9 runs/direction9/rajasthan_dir9.csv] [--p 0.7]

Vectors per frame (from scripts/extract_dir9.py, Rajasthan, this pipeline's top-4 candidates):
  D  = (c_best - c_runner)/f_best   difference of the 9 direction scores of coarse #1 and coarse #2, over the fine score of #1
  A  = c_best / f_best              direction share profile of the best candidate (sums to 1)
  DA = both stacked (18)
PCA is fitted on the training frames only (inside every leave-one-out fold), the plane is an L2 logistic regression on the
2 or 3 component scores. Labels: right <= 2 sigma, wrong > 8 sigma (2-8 sigma frames are scored but not fitted).
Stage 1: all frames, a frame is answered when P(right) >= p_t (refused otherwise). Stage 2: only frames the relgap rule
refuses; a frame is released when P(right) >= p.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refused_zone_properties as R  # noqa: E402
from refused_zone_plane import logreg, prob  # noqa: E402

C = [f"c{i}" for i in range(9)]


def vectors(dir9, f):
    b = dir9[dir9["rank"] == 0].set_index("filename"); r = dir9[dir9["rank"] == 1].set_index("filename")
    fb = b.fine.reindex(f.filename).values
    cb = b[C].reindex(f.filename).values; cr = r[C].reindex(f.filename).values
    D = (cb - cr) / fb[:, None]
    A = cb / fb[:, None]
    return dict(D=D, A=A, DA=np.hstack([D, A]))


def pca_fit(X, k):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    U, S, Vt = np.linalg.svd((X - mu) / sd, full_matrices=False)
    return mu, sd, Vt[:k], (S ** 2 / (S ** 2).sum())[:k]


def pca_tr(X, p):
    mu, sd, V, _ = p
    return ((X - mu) / sd) @ V.T


def loo_probs(X, y, fit_mask, k, extra=None):
    """Leave-one-out P(right) for every frame (PCA + logistic fitted without it, on fit_mask frames)."""
    n = len(y); P = np.full(n, np.nan)
    for i in range(n):
        tr = fit_mask.copy(); tr[i] = False
        p = pca_fit(X[tr], k)
        Z = pca_tr(X, p)
        if extra is not None:
            Z = np.hstack([Z, extra])
        m, s = Z[tr].mean(0), Z[tr].std(0) + 1e-9
        w = logreg((Z[tr] - m) / s, y[tr])
        P[i] = prob(w, ((Z[i:i + 1] - m) / s))[0]
    return P


def auc(x, y):
    a, b = x[y == 1], x[y == 0]
    return ((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir9", default="runs/direction9/rajasthan_dir9.csv")
    ap.add_argument("--p", type=float, default=0.7)
    a = ap.parse_args()
    f = R.build(R.FIT)
    d9 = pd.read_csv(a.dir9)
    V = vectors(d9, f)
    ok = np.isfinite(V["D"]).all(1)
    print(f"frames with all 9 channels for coarse #1 and #2: {ok.sum()}/{len(f)}")
    o = f.outcome.values; right = (o == "right"); wrong = (o == "wrong"); fitm = (right | wrong) & ok
    y = right.astype(float)
    pts = f.points_all.values; N = len(f); ref = f.refused.values
    s_rule = np.where(ref, 0.0, pts).sum() / (10 * N)
    print(f"stage 1 as is (relgap <= 0.227): score {s_rule:.3f}; relgap AUC right vs wrong, all frames {auc(f.relgap.values[fitm], y[fitm]):.3f}")
    rows = []
    store = {}
    for name in ("D", "A", "DA"):
        for k in (2, 3):
            X = V[name]
            # stage 2: frames inside the refused zone only
            z = ref & ok
            P2 = np.full(N, np.nan); idx = np.where(z)[0]
            Pz = loo_probs(X[idx], y[idx], fitm[idx], k)
            P2[idx] = Pz
            m2 = z & fitm
            A2 = auc(P2[m2], y[m2])
            rel = z & (P2 >= a.p)
            g2 = pts[rel].sum() / (10 * N)
            # stage 1: every frame
            idx1 = np.where(ok)[0]
            P1 = np.full(N, np.nan); P1[idx1] = loo_probs(X[idx1], y[idx1], fitm[idx1], k)
            m1 = ok & fitm
            A1 = auc(P1[m1], y[m1])
            # stage-1 score at the threshold with the best leave-one-out points (in-sample on the LOO scores)
            best = max(((np.where(P1[ok] >= t, pts[ok], 0.0).sum() / (10 * N)), t) for t in np.unique(P1[ok]))
            # stage 1 with relgap plus the plane (plane score as one extra input would need refit; report separately)
            rows.append([name, k, f"{A2:.2f}", f"{(rel & right).sum()}/{(z & right).sum()}", f"{(rel & wrong).sum()}/{(z & wrong).sum()}", f"{g2:+.3f}",
                         f"{A1:.2f}", f"{best[0]:.3f} (t={best[1]:.2f})"])
            store[(name, k)] = (P1, P2)
    T = pd.DataFrame(rows, columns=["vector", "PCs", "stage-2 LOO AUC", "right released", "wrong released", "stage-2 gain", "stage-1 LOO AUC", "stage-1 score at best t"])
    print("\nLeave-one-out, Rajasthan (this pipeline):\n" + R.md(T))
    print(f"\nreference: stage-1 relgap rule score {s_rule:.3f} (AUC {auc(f.relgap.values[fitm], y[fitm]):.3f}); stage-2 fine_margin>0.146 OR rel14>0.232: +0.063")
    pd.to_pickle(dict(P=store, f=f, V=V, ok=ok), "runs/direction9/dir9_loo.pkl")


if __name__ == "__main__":
    main()
