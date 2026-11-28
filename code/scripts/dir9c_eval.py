"""Coarse-only version of the 9-direction plane: D from the COARSE scores of the top-2 coarse peaks (no fine search), + relgap.

    python scripts/dir9c_eval.py [--k 2]

D_k = (c_k(1) - c_k(2)) / s(1), c_k = direction-k piece of the coarse score of coarse peak i (scripts/extract_dir9_coarse.py),
s(1) = sum of the 9 pieces of peak 1 (= its coarse score up to FFT rounding). z-score -> PCA (k components) -> [PCs, relgap] standardised -> L2 logistic -> answer if P >= t.
Everything is fitted on Rajasthan 182 only (right <= 2 sigma vs wrong > 8 sigma; 2-8 sigma frames not fitted); t = the threshold
with the most points on the leave-one-out probabilities. Applied unchanged to Rajasthan 108 (500-800 m) and Changsha (< 1700 m).
Also reports leave-one-AREA-out on the 182 (frames chained when their truth positions are within 400 m = one area).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refused_zone_properties as R  # noqa: E402
from dir9_plane import auc, pca_fit, pca_tr  # noqa: E402
from dir9_validate import fit_predict  # noqa: E402
from evaluate import load  # noqa: E402
from refused_zone_plane import logreg, prob  # noqa: E402

C9 = [f"c{i}" for i in range(9)]


def vectors_c(d9, f):
    b = d9[d9["rank"] == 0].set_index("filename"); r = d9[d9["rank"] == 1].set_index("filename")
    sb = b.sum_c.reindex(f.filename).values   # = the coarse score of peak 1 up to FFT rounding (Rajasthan 0.003, Changsha up to 0.04)
    return (b[C9].reindex(f.filename).values - r[C9].reindex(f.filename).values) / sb[:, None]


def pooled_108():
    f = load("runs/rajasthan_108_500_800_this_folder/pred.csv", "test_sets/rajasthan_108_frames_500_800m.csv", "relgap", None)
    f["relgap"] = f.stat
    f["outcome"] = np.select([f.err_sigma <= 2, f.err_sigma > 8], ["right", "wrong"], "between")
    return f


def clusters(f, meta, link_m=400):
    m = pd.read_csv(meta).set_index("filename")
    la, lo = m.loc[f.filename, "lat_gtruth"].values, m.loc[f.filename, "lon_gtruth"].values
    X = np.c_[(la - la.mean()) * 111320, (lo - lo.mean()) * 111320 * np.cos(np.radians(la.mean()))]
    return fcluster(linkage(X, "single"), link_m, "distance")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--k", type=int, default=2)
    a = ap.parse_args()
    f1, fc, f8 = R.build(R.FIT), R.build("Changsha 360"), pooled_108()
    V1 = vectors_c(pd.read_csv("runs/direction9/rajasthan_dir9c.csv"), f1)
    Vc = vectors_c(pd.read_csv("runs/direction9/changsha_dir9c.csv"), fc)
    V8 = vectors_c(pd.read_csv("runs/direction9/rajasthan108_dir9c.csv"), f8)
    for n, V, f in (("Rajasthan 182", V1, f1), ("Changsha", Vc, fc), ("Rajasthan 108", V8, f8)):
        print(f"{n}: {np.isfinite(V).all(1).sum()}/{len(f)} frames with coarse 9-direction vectors")
    N1 = len(f1); o = f1.outcome.values; y = (o == "right").astype(float); fit = o != "between"; p1 = f1.points_all.values
    E1, Ec, E8 = f1[["relgap"]].values, fc[["relgap"]].values, f8[["relgap"]].values
    old1 = f1.relgap.values > 0.227
    g = clusters(f1, "test_sets/rajasthan_182_frames_800_2000m.csv")
    print(f"\nreference old rule: Rajasthan 182 {p1[old1].sum():.0f} pts ({p1[old1].sum()/(10*N1):.3f}) | relgap AUC {auc(f1.relgap.values[fit], y[fit]):.3f}")
    rows = []
    store = {}
    for k in (2, 3):
        Pf = np.zeros(N1); Pa = np.zeros(N1)
        for i in range(N1):
            tr = fit.copy(); tr[i] = False
            Pf[i] = fit_predict(V1, y, tr, k, E1, V1[i:i + 1], E1[i:i + 1])[0][0]
        for gg in set(g):
            te = g == gg; tr = fit & ~te
            Pa[te] = fit_predict(V1, y, tr, k, E1, V1[te], E1[te])[0]
        t = max((np.where(Pf >= t, p1, 0).sum(), t) for t in np.unique(Pf))[1]
        ta = max((np.where(Pa >= t, p1, 0).sum(), t) for t in np.unique(Pa))[1]
        Pc, _, _ = fit_predict(V1, y, fit, k, E1, Vc, Ec)
        P8, _, _ = fit_predict(V1, y, fit, k, E1, V8, E8)
        ans1, ansA = Pf >= t, Pa >= ta
        ansc = np.where(np.isfinite(Pc), Pc >= t, fc.relgap.values > 0.227)
        ans8 = np.where(np.isfinite(P8), P8 >= t, f8.relgap.values > 0.227)
        kc = fc.outcome.values != "between"; yc = (fc.outcome.values == "right").astype(float)
        k8 = f8.outcome.values != "between"; y8 = (f8.outcome.values == "right").astype(float)
        rows.append([f"coarse D {k} PCs + relgap", f"{auc(Pf[fit], y[fit]):.3f}", f"{t:.2f}", f"{p1[ans1].sum()/(10*N1):.3f}", int((ans1 & (o == 'wrong')).sum()),
                     f"{p1[ansA].sum()/(10*N1):.3f} (t={ta:.2f})", f"{auc(Pc[kc], yc[kc]):.3f}", f"{fc.points_all.values[ansc].sum()/(10*len(fc)):.3f}", int((ansc & (fc.outcome.values == 'wrong')).sum()),
                     f"{f8.points_all.values[ans8].sum()/(10*len(f8)):.3f}", int((ans8 & (f8.outcome.values == 'wrong')).sum()), f"{auc(P8[k8], y8[k8]):.3f}"])
        store[k] = (ans1, ansA, ansc, ans8, t)
    oldc = ~fc.refused.values; old8 = f8.relgap.values > 0.227
    rows.insert(0, ["old relgap <= 0.227", f"{auc(f1.relgap.values[fit], y[fit]):.3f}", "0.227", f"{p1[old1].sum()/(10*N1):.3f}", 0, f"{p1[old1].sum()/(10*N1):.3f}",
                    f"{auc(fc.relgap.values[kc], yc[kc]):.3f}", f"{fc.points_all.values[oldc].sum()/(10*len(fc)):.3f}", 0, f"{f8.points_all.values[old8].sum()/(10*len(f8)):.3f}", int((old8 & (f8.outcome.values == 'wrong')).sum()), f"{auc(f8.relgap.values[k8], y8[k8]):.3f}"])
    ts = np.unique(f1.relgap.values); bt = max((np.where(f1.relgap.values > t, p1, 0).sum(), t) for t in ts)[1]
    at, a8, ac = f1.relgap.values > bt, f8.relgap.values > bt, fc.relgap.values > bt
    rows.insert(1, [f"relgap re-tuned (> {bt:.3f})", "", f"{bt:.3f}", f"{p1[at].sum()/(10*N1):.3f}", int((at & (o == 'wrong')).sum()), "", "", f"{fc.points_all.values[ac].sum()/(10*len(fc)):.3f}", int((ac & (fc.outcome.values == 'wrong')).sum()),
                    f"{f8.points_all.values[a8].sum()/(10*len(f8)):.3f}", int((a8 & (f8.outcome.values == 'wrong')).sum()), ""])
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
    print("\n" + pd.DataFrame(rows, columns=["rule", "Raj182 AUC(LOO)", "t", "Raj182 score (LOO)", "wrong", "Raj182 score (leave-area-out)", "Chs AUC", "Chs score", "Chs wrong", "Raj108 score", "Raj108 wrong", "Raj108 AUC"]).to_string(index=False))
    # pooled 500-2000 m and per-height tables for k=2
    k = a.k
    ans1, ansA, ansc, ans8, t = store[k]
    p8 = f8.points_all.values
    tot = lambda a1, a2: (p1[a1].sum() + p8[a2].sum())
    print(f"\npooled 500-2000 m (290 frames, max 2900): old {tot(old1, old8):.0f} ({tot(old1, old8)/2900:.3f}) | relgap re-tuned {tot(at, a8):.0f} ({tot(at, a8)/2900:.3f}) | "
          f"coarse plane {k} PCs (LOO) {tot(ans1, ans8):.0f} ({tot(ans1, ans8)/2900:.3f}) | coarse plane (leave-area-out) {tot(ansA, ans8):.0f} ({tot(ansA, ans8)/2900:.3f})  [fine plane (LOO): 1931 (0.666)]")
    sb = pd.cut(f1.err_sigma, [-1, 1, 2, 4, 8, 1e9], labels=["<=1s", "1-2s", "2-4s", "4-8s", ">8s"])
    out = []
    for lo, hi in [(800, 1200), (1200, 1600), (1600, 2000), (800, 2000)]:
        m = ((f1.alt >= lo) & (f1.alt < hi)).values; n = int(m.sum())
        for name, aa in (("old 0.227", old1), (f"coarse plane {k} PCs", ans1)):
            out.append([f"{lo}-{hi} m ({n})", name] + [f"{100*((sb == l).values & aa & m).sum()/n:.1f}" for l in ["<=1s", "1-2s", "2-4s", "4-8s", ">8s"]] + [f"{100*(m & ~aa).sum()/n:.1f}", int(p1[aa & m].sum()), f"{p1[aa & m].sum()/(10*n):.3f}"])
    print("\nRajasthan 182 by height (leave-one-out):\n" + pd.DataFrame(out, columns=["height (frames)", "rule", "<=1s %", "1-2s %", "2-4s %", "4-8s %", ">8s wrong %", "refused %", "points", "score"]).to_string(index=False))
    sbc = pd.cut(fc.err_sigma, [-1, 1, 2, 4, 8, 1e9], labels=["<=1s", "1-2s", "2-4s", "4-8s", ">8s"])
    pc = fc.points_all.values; out = []
    for lo, hi in [(0, 800), (800, 1200), (1200, 1600), (0, 1700)]:
        m = ((fc.alt >= lo) & (fc.alt < hi)).values; n = int(m.sum())
        for name, aa in (("old 0.227", oldc), (f"coarse plane {k} PCs", ansc)):
            out.append([f"{lo}-{hi} m ({n})", name] + [f"{100*((sbc == l).values & aa & m).sum()/n:.1f}" for l in ["<=1s", "1-2s", "2-4s", "4-8s", ">8s"]] + [f"{100*(m & ~aa).sum()/n:.1f}", int(pc[aa & m].sum()), f"{pc[aa & m].sum()/(10*n):.3f}"])
    print("\nChangsha (<1700 m) by height (plane fitted on Rajasthan):\n" + pd.DataFrame(out, columns=["height (frames)", "rule", "<=1s %", "1-2s %", "2-4s %", "4-8s %", ">8s wrong %", "refused %", "points", "score"]).to_string(index=False))
    # final model constants (k PCs), as a relgap threshold when k == 2
    p = pca_fit(V1[fit], k); Z = np.hstack([pca_tr(V1, p), E1]); m_, s_ = Z[fit].mean(0), Z[fit].std(0) + 1e-9
    w = logreg((Z[fit] - m_) / s_, y[fit]); np.set_printoptions(precision=4, suppress=True, linewidth=200)
    print(f"\nFINAL coarse model, {k} PCs (fitted on all 148 right + 26 wrong Rajasthan 182 frames), t = {t:.2f}\n mu_D {p[0]}\n sd_D {p[1]}\n V\n{p[2]}\n variance kept {p[3]}\n input means {m_}\n input stds {s_}\n logistic bias, weights {w}")
    if k == 2:
        lg = np.log(t / (1 - t)); b, w1, w2, w3 = w
        thr = lambda PC1, PC2: m_[2] + s_[2] * (lg - b - w1 * (PC1 - m_[0]) / s_[0] - w2 * (PC2 - m_[1]) / s_[1]) / w3
        print(f" as a relgap threshold: answer iff relgap >= {thr(0, 0):.4f} {thr(1, 0) - thr(0, 0):+.4f}*PC1 {thr(0, 1) - thr(0, 0):+.4f}*PC2")


if __name__ == "__main__":
    main()
