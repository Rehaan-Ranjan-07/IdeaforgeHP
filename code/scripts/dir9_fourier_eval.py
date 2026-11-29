"""Fixed Fourier basis in place of the fitted PCA of the 9-direction vectors ("a PCA that needs no fitting").

    python -X utf8 scripts/dir9_fourier_eval.py [--out reports/dir9_fourier]

Why it should work. The 9 CFOG channels are unsigned directions 20 degrees apart (one full period over 180 degrees). Turning the
scene by 20 degrees shifts every 9-vector by one channel (circularly), so over many scenes the covariance of any such vector only
depends on the channel distance: it is circulant, and the principal components of a circulant covariance are always the Fourier
basis (constant, cos/sin 2phi, cos/sin 4phi, ...). That basis is known before seeing any data, so nothing is fitted for the
projection. CFOG's 0.25/0.5/0.25 smoothing across directions keeps 100 / 88 / 59 / 25 / 3 % of the waves j = 0..4, so the
5 channels j <= 2 keep nearly everything.

Vectors (as in scripts/fit_pca_rule.py): D_k = (c_k(1) - c_k(2)) / sum_k c_k(1), the per-direction share by which candidate 1
beats candidate 2 (coarse scores: runs/direction9/*_dir9c.csv; fine scores: *_dir9.csv).
Projection: F = B D with B = fourier_basis(9, 5), rows [1/3 const, cos 2phi, sin 2phi, cos 4phi, sin 4phi] (orthonormal).
  F0 = sum_k D_k / 3 = (s1 - s2) / (3 s1) = relgap / 3 for the coarse vectors, so F0 is dropped wherever relgap is an input.
Variants (all: inputs standardised, L2 logistic, answer if P(right) >= t; only the logistic weights and t are fitted):
  pca2      fitted z-score + PCA, 2 PCs, + relgap                 (the current rule, for reference)
  four4     [F1c, F1s, F2c, F2s] + relgap                         (all 5 Fourier channels, F0 = relgap)
  four2     [F2c, F2s] + relgap                                   (the 2 Fourier channels with the most variance, 4 phi)
  amp2      [|F1|, |F2|] + relgap                                 (rotation invariant: the size of each wave, not its direction)
  amp1      [|F2|] + relgap                                       (rotation invariant, one input)
Tests: Rajasthan 182 leave-one-out and leave-one-AREA-out (35 areas, nested threshold, as scripts in 26th Nov_sobel5_top4_PCA/
area_holdout.py); model fitted on all Rajasthan 182 applied unchanged to Changsha (< 1700 m, base CFOG logs) and Rajasthan 108.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import refused_zone_properties as R  # noqa: E402
from dir9_plane import auc, pca_fit, pca_tr  # noqa: E402
from dir9c_eval import clusters, pooled_108  # noqa: E402
from refused_zone_plane import logreg  # noqa: E402

C9 = [f"c{i}" for i in range(9)]
D9 = ROOT / "runs/direction9"
SRC = {"coarse": dict(raj="rajasthan_dir9c.csv", chs="changsha_dir9c.csv", r108="rajasthan108_dir9c.csv"),
       "fine": dict(raj="rajasthan_dir9.csv", chs="changsha_dir9.csv", r108="rajasthan108_dir9.csv")}
VARIANTS = ["pca2", "four4", "four2", "amp2", "amp1"]
LABEL = {"pca2": "fitted PCA, 2 PCs + relgap (current)", "four4": "Fourier [F1, F2] (4 ch) + relgap",
         "four2": "Fourier [F2c, F2s] (4phi) + relgap", "amp2": "Fourier |F1|, |F2| + relgap", "amp1": "Fourier |F2| + relgap"}


def fourier_basis(n: int = 9, k: int = 5) -> np.ndarray:
    """(k, n) orthonormal rows: constant, then cos/sin pairs of the 1st, 2nd ... circular harmonic over the n channels."""
    j = np.arange(n)
    rows = [np.full(n, 1 / np.sqrt(n))]
    m = 1
    while len(rows) < k:
        rows += [np.sqrt(2 / n) * np.cos(2 * np.pi * m * j / n), np.sqrt(2 / n) * np.sin(2 * np.pi * m * j / n)]
        m += 1
    return np.array(rows[:k])


B5 = fourier_basis(9, 5)


def project(X: np.ndarray) -> np.ndarray:
    """9 channels -> 5 Fourier channels (one matrix multiply)."""
    return X @ B5.T


def dvec(d9: pd.DataFrame, f: pd.DataFrame) -> np.ndarray:
    b = d9[d9["rank"] == 0].set_index("filename").reindex(f.filename)
    r = d9[d9["rank"] == 1].set_index("filename").reindex(f.filename)
    return (b[C9].values - r[C9].values) / b[C9].values.sum(1, keepdims=True)


def raw_inputs(kind: str, D: np.ndarray) -> np.ndarray:
    """Fixed (unfitted) inputs of a variant, before the relgap column. pca2 returns D itself (projected inside fit)."""
    if kind == "pca2":
        return D
    F = project(D)
    if kind == "four4":
        return F[:, 1:5]
    if kind == "four2":
        return F[:, 3:5]
    a1, a2 = np.hypot(F[:, 1], F[:, 2]), np.hypot(F[:, 3], F[:, 4])
    if kind == "amp2":
        return np.c_[a1, a2]
    if kind == "amp1":
        return a2[:, None]
    raise ValueError(kind)


def fit(kind, X, rg, y, mask):
    """X = raw_inputs(kind, D). Returns a model dict; only pca2 fits a projection."""
    M = dict(kind=kind)
    if kind == "pca2":
        M["p"] = pca_fit(X[mask], 2)
        Z = pca_tr(X, M["p"])
    else:
        Z = X
    U = np.c_[Z, rg]
    M["m"], M["s"] = U[mask].mean(0), U[mask].std(0) + 1e-9
    M["w"] = logreg((U[mask] - M["m"]) / M["s"], y[mask])
    return M


def prob(M, X, rg):
    Z = pca_tr(X, M["p"]) if M["kind"] == "pca2" else X
    u = (np.c_[Z, rg] - M["m"]) / M["s"]
    return 1 / (1 + np.exp(-(M["w"][0] + u @ M["w"][1:])))


def best_t(P, pts, fallback):
    ok = np.isfinite(P)
    return max((pts[np.where(ok, P >= t, fallback)].sum(), t) for t in np.unique(P[ok]))[1]


def loo(kind, X, rg, y, mask, ok):
    P = np.full(len(y), np.nan)
    for i in np.where(ok)[0]:
        m = mask.copy(); m[i] = False
        P[i] = prob(fit(kind, X, rg, y, m), X[i:i + 1], rg[i:i + 1])[0]
    return P


def area_out(kind, X, rg, y, mask, ok, areas, pts, old):
    """Leave-one-area-out; t chosen on the training areas only (inner leave-one-area-out)."""
    n = len(y); P = np.full(n, np.nan); ans = old.copy()
    for a in np.unique(areas):
        te = areas == a; trm = mask & ~te
        Pin = np.full(n, np.nan)
        for b in np.unique(areas[~te]):
            tb = areas == b; m2 = trm & ~tb
            if m2.sum() < 20 or len(np.unique(y[m2])) < 2:
                continue
            sel = tb & ok
            if sel.any():
                Pin[sel] = prob(fit(kind, X, rg, y, m2), X[sel], rg[sel])
        trn = ~te
        t = best_t(Pin[trn], pts[trn], old[trn])
        sel = te & ok
        P[sel] = prob(fit(kind, X, rg, y, trm), X[sel], rg[sel])
        ans[te] = np.where(np.isfinite(P[te]), P[te] >= t, old[te])
    return P, ans


def md(rows, cols):
    return "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n" + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in rows)


def spectrum_table(Ds):
    rows = []
    F9 = fourier_basis(9, 9)
    for name, D in Ds.items():
        D = D[np.isfinite(D).all(1)]
        v = (D @ F9.T).var(0); share = np.r_[v[0], v[1] + v[2], v[3] + v[4], v[5] + v[6], v[7] + v[8]] / v.sum()
        w = np.sort(np.linalg.eigvalsh(np.cov(D.T)))[::-1]
        U = np.linalg.eigh(np.cov(D.T))[1][:, ::-1]
        inside = [np.linalg.norm(B5 @ U[:, i]) for i in range(3)]
        rows.append([name, len(D)] + [f"{100 * s:.1f}" for s in share] + [f"{100 * v[:5].sum() / v.sum():.1f}", f"{100 * w[:5].sum() / w.sum():.1f}",
                                                                           " / ".join(f"{x:.3f}" for x in inside)])
    return md(rows, ["vectors D", "frames", "j=0 const %", "j=1 2phi %", "j=2 4phi %", "j=3 6phi %", "j=4 8phi %",
                     "5 Fourier ch. keep %", "best 5 PCs keep %", "PC1/PC2/PC3 inside the 5 Fourier ch."])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="reports/dir9_fourier")
    ap.add_argument("--boot", type=int, default=5000)
    a = ap.parse_args()
    f1, fc, f8 = R.build(R.FIT), R.build("Changsha 360"), pooled_108()
    n = len(f1); o = f1.outcome.values; y = (o == "right").astype(float); pts = f1.points_all.values; rg = f1.relgap.values
    old = rg > 0.227
    areas = clusters(f1, str(ROOT / "test_sets/rajasthan_182_frames_800_2000m.csv"))
    ua = np.unique(areas)
    oc, o8 = fc.outcome.values, f8.outcome.values
    pc, p8 = fc.points_all.values, f8.points_all.values
    oldc, old8 = fc.relgap.values > 0.227, f8.relgap.values > 0.227
    out = [f"# Fixed Fourier basis vs fitted PCA for the 9-direction refusal plane\n\nRajasthan 182: {n} frames, {len(ua)} areas, "
           f"{int((o == 'right').sum())} right / {int((o == 'wrong').sum())} wrong. Score = points / (10 x frames).\n"]
    Ds = {}
    per_area = {}
    for stage in ("coarse", "fine"):
        s = SRC[stage]
        D1 = dvec(pd.read_csv(D9 / s["raj"]), f1); Dc = dvec(pd.read_csv(D9 / s["chs"]), fc); D8 = dvec(pd.read_csv(D9 / s["r108"]), f8)
        Ds[f"Rajasthan 182 {stage}"] = D1; Ds[f"Changsha {stage}"] = Dc
        ok1, okc, ok8 = np.isfinite(D1).all(1), np.isfinite(Dc).all(1), np.isfinite(D8).all(1)
        mask = (o != "between") & ok1
        kc, k8 = (oc != "between") & okc, (o8 != "between") & ok8
        yc, y8 = (oc == "right").astype(float), (o8 == "right").astype(float)
        rows = [["old relgap <= 0.227", "-", f"{auc(rg[mask], y[mask]):.3f}", f"{pts[old].sum() / (10 * n):.3f}", int(((o == 'right') & ~old).sum()), 0,
                 f"{pts[old].sum() / (10 * n):.3f}", int(((o == 'right') & ~old).sum()), 0, f"{auc(fc.relgap.values[kc], yc[kc]):.3f}",
                 f"{pc[oldc].sum() / (10 * len(fc)):.3f}", int((oldc & (oc == 'wrong')).sum()), f"{p8[old8].sum() / (10 * len(f8)):.3f}", int((old8 & (o8 == 'wrong')).sum())]]
        consts = []
        for kind in VARIANTS:
            X1, Xc, X8 = raw_inputs(kind, D1), raw_inputs(kind, Dc), raw_inputs(kind, D8)
            npar = (X1.shape[1] if kind != "pca2" else 2) + 2  # logistic: inputs + relgap + bias
            Pl = loo(kind, X1, rg, y, mask, ok1)
            t = best_t(Pl, pts, old); ansl = np.where(ok1, Pl >= t, old)
            Pa, ansa = area_out(kind, X1, rg, y, mask, ok1, areas, pts, old)
            M = fit(kind, X1, rg, y, mask)
            Pc = np.full(len(fc), np.nan); Pc[okc] = prob(M, Xc[okc], fc.relgap.values[okc])
            P8 = np.full(len(f8), np.nan); P8[ok8] = prob(M, X8[ok8], f8.relgap.values[ok8])
            ansc = np.where(okc, Pc >= t, oldc); ans8 = np.where(ok8, P8 >= t, old8)
            fitted = "PCA (2x9 + 18 z-score) + logistic" if kind == "pca2" else "logistic only"
            rows.append([LABEL[kind], f"{fitted}, {npar} weights", f"{auc(Pl[mask], y[mask]):.3f}", f"{pts[ansl].sum() / (10 * n):.3f} (t={t:.2f})",
                         int(((o == 'right') & ~ansl).sum()), int(((o == 'wrong') & ansl).sum()),
                         f"**{pts[ansa].sum() / (10 * n):.3f}**", int(((o == 'right') & ~ansa).sum()), int(((o == 'wrong') & ansa).sum()),
                         f"{auc(Pc[kc], yc[kc]):.3f}", f"{pc[ansc].sum() / (10 * len(fc)):.3f}", int((ansc & (oc == 'wrong')).sum()),
                         f"{p8[ans8].sum() / (10 * len(f8)):.3f}", int((ans8 & (o8 == 'wrong')).sum())])
            per_area[(stage, kind)] = np.array([pts[(areas == g) & ansa].sum() for g in ua])
            if kind in ("amp2", "amp1"):
                lg = np.log(t / (1 - t)); w = M["w"]; m, sd = M["m"], M["s"]; ni = X1.shape[1]
                # answer iff w0 + sum_i w_i (u_i - m_i)/s_i >= logit(t), solved for relgap (last input)
                c0 = m[ni] + sd[ni] * (lg - w[0] + sum(w[1 + i] * m[i] / sd[i] for i in range(ni))) / w[1 + ni]
                cs = [-sd[ni] * w[1 + i] / sd[i] / w[1 + ni] for i in range(ni)]
                names = ["|F1|", "|F2|"] if kind == "amp2" else ["|F2|"]
                consts.append(f"- {LABEL[kind]} ({stage}), fitted on all of Rajasthan 182, t = {t:.3f}: **answer iff relgap >= {c0:.4f} "
                              + " ".join(f"{c:+.4f}*{nm}" for c, nm in zip(cs, names)) + "**")
        per_area[(stage, "old")] = np.array([pts[(areas == g) & old].sum() for g in ua])
        cols = ["rule", "fitted", "Raj182 LOO AUC", "Raj182 LOO score", "right refused", "wrong answered",
                "Raj182 area held out", "right refused", "wrong answered", "Changsha AUC", "Changsha score", "Changsha wrong", "Raj108 score", "Raj108 wrong"]
        out.append(f"\n## {stage.capitalize()} scores of candidates 1-2\n\n" + md(rows, cols) + "\n")
        if consts:
            out.append("\nThe rotation-invariant rules written as a moving relgap bar (|F1|, |F2| = amplitudes of the 2phi / 4phi waves of D):\n\n" + "\n".join(consts) + "\n")
    # paired per-area comparison (area held out) against the fitted PCA and the old rule
    rng = np.random.default_rng(0); rows = []
    for stage in ("coarse", "fine"):
        for kind in VARIANTS[1:]:
            for ref in ("pca2", "old"):
                d = per_area[(stage, kind)] - per_area[(stage, ref)]
                bs = [d[rng.integers(0, len(d), len(d))].sum() for _ in range(a.boot)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                rows.append([stage, LABEL[kind], "fitted PCA" if ref == "pca2" else "old relgap 0.227", int(d.sum()), f"{d.sum() / (10 * n):+.3f}",
                             f"[{lo / (10 * n):+.3f}, {hi / (10 * n):+.3f}]", f"{int((d > 0).sum())} / {int((d == 0).sum())} / {int((d < 0).sum())}"])
    out.append("\n## Paired over the 35 areas (Rajasthan 182, area held out)\n\n"
               + md(rows, ["stage", "rule", "against", "points", "score diff", "95% CI (area bootstrap)", "areas better / same / worse"]) + "\n")
    out.append("\n## Where the variance of D sits (Fourier frequency j; 9 channels over 180 deg, so j = 1 is cos/sin 2phi)\n\n" + spectrum_table(Ds) + "\n")
    txt = "\n".join(out)
    print(txt)
    Path(ROOT / (a.out + "_tables.md")).write_text(txt + "\n", encoding="utf-8")
    print("\nwrote", a.out + "_tables.md")


if __name__ == "__main__":
    main()
