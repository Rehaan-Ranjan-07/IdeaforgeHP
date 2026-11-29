"""Apply the Rajasthan-fitted 9-direction PCA planes (scripts/dir9_plane.py) unchanged to Changsha (frames below 1700 m).

    python scripts/dir9_validate.py [--rajasthan runs/direction9/rajasthan_dir9.csv] [--changsha runs/direction9/changsha_dir9.csv]
                                    [--p 0.7] [--out reports/dir9_pca_validation]

Stage 1: all frames; the plane is fitted on all Rajasthan frames (right vs wrong), a frame is answered when P(right) >= t1
  (t1 = best leave-one-out threshold on Rajasthan, as in dir9_plane.py); score = points / (10 x frames), refused = 0.
Stage 2: only frames refused by relgap <= 0.227; plane fitted on Rajasthan's refused frames; released when P(right) >= p.
Variants: the 9-direction vectors D / A / DA with 2 or 3 PCs, alone ("PCA only") or together with the scalar scores
(stage 1: relgap; stage 2: relgap, rel14, fine_margin) so the added value of the directions shows.
Changsha was run with the base CFOG (Sobel 3x3), the 9-direction split uses the same kernel, so the vectors are consistent
with its logged scores (reproduced to 0.001).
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
from dir9_plane import auc, pca_fit, pca_tr, vectors  # noqa: E402
from refused_zone_plane import logreg, prob  # noqa: E402

SC1, SC2 = ["relgap"], ["relgap", "rel14", "fine_margin"]


def boot(x, y, n=1500, seed=0):
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    b = [auc(x[s], y[s]) for s in (np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))] for _ in range(n))]
    return np.percentile(b, [2.5, 97.5])


def fit_predict(Xtr, ytr, fit, k, Etr, Xte, Ete):
    p = pca_fit(Xtr[fit], k)
    Ztr, Zte = pca_tr(Xtr, p), pca_tr(Xte, p)
    if Etr is not None:
        Ztr, Zte = np.hstack([Ztr, Etr]), np.hstack([Zte, Ete])
    m, s = Ztr[fit].mean(0), Ztr[fit].std(0) + 1e-9
    w = logreg((Ztr[fit] - m) / s, ytr[fit])
    return prob(w, (Zte - m) / s), p, w


def loo_best_t(X, y, fit, k, E, pts, N):
    """Rajasthan stage-1: leave-one-out probabilities and the threshold with the most points on them."""
    n = len(y); P = np.zeros(n)
    for i in range(n):
        tr = fit.copy(); tr[i] = False
        P[i] = fit_predict(X[tr], y[tr], np.ones(tr.sum(), bool) if False else fit[tr], k, None if E is None else E[tr], X[i:i + 1], None if E is None else E[i:i + 1])[0][0]
    best = max((np.where(P >= t, pts, 0.0).sum() / (10 * N), t) for t in np.unique(P))
    return P, best[1], best[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rajasthan", default="runs/direction9/rajasthan_dir9.csv")
    ap.add_argument("--changsha", default="runs/direction9/changsha_dir9.csv")
    ap.add_argument("--p", type=float, default=0.7)
    ap.add_argument("--out", default="reports/dir9_pca_validation")
    a = ap.parse_args()
    fr, fc = R.build(R.FIT), R.build("Changsha 360")
    Vr, Vc = vectors(pd.read_csv(a.rajasthan), fr), vectors(pd.read_csv(a.changsha), fc)
    okr, okc = np.isfinite(Vr["D"]).all(1), np.isfinite(Vc["D"]).all(1)
    print(f"Rajasthan {okr.sum()}/{len(fr)} frames, Changsha {okc.sum()}/{len(fc)} frames with 9-direction data")
    Nr, Nc = len(fr), len(fc)
    out = {}
    for stage in (1, 2):
        rows = []
        mr = okr if stage == 1 else (okr & fr.refused.values)
        mc = okc if stage == 1 else (okc & fc.refused.values)
        orr, occ = fr.outcome.values, fc.outcome.values
        yr, yc = (orr == "right").astype(float), (occ == "right").astype(int)
        fit_r = mr & (orr != "between")
        ptsr, ptsc = fr.points_all.values, fc.points_all.values
        ceil_c = ptsc[fc.refused.values & (occ != "wrong") & okc].sum() / (10 * Nc)
        scal = SC1 if stage == 1 else SC2
        Er_all = fr[scal].values; Ec_all = fc[scal].values
        # references
        sr_rule = np.where(fr.refused.values, 0.0, ptsr).sum() / (10 * Nr)
        sc_rule = np.where(fc.refused.values, 0.0, ptsc).sum() / (10 * Nc)
        for name in ("D", "A", "DA"):
            for k in (2, 3):
                for use_e in (False, True):
                    Xr, Xc = Vr[name], Vc[name]
                    Er = Er_all if use_e else None; Ec = Ec_all if use_e else None
                    idx = np.where(mr)[0]
                    # Rajasthan leave-one-out (stage 1 also gives the answer threshold)
                    Pl = np.zeros(len(idx))
                    for j, i in enumerate(idx):
                        tr = fit_r[idx].copy(); tr[j] = False
                        Pl[j] = fit_predict(Xr[idx], yr[idx], tr, k, None if Er is None else Er[idx], Xr[idx][j:j + 1], None if Er is None else Er[idx][j:j + 1])[0][0]
                    kk = fit_r[idx]
                    A_r = auc(Pl[kk], yr[idx][kk])
                    # final plane on all Rajasthan frames of this stage -> Changsha
                    Pc, p, w = fit_predict(Xr[idx], yr[idx], fit_r[idx], k, None if Er is None else Er[idx], Xc[mc], None if Ec is None else Ec[mc])
                    kc = (occ[mc] != "between")
                    A_c = auc(Pc[kc], yc[mc][kc]); lo, hi = boot(Pc[kc], yc[mc][kc])
                    row = dict(vector=name, PCs=k, inputs="+".join(["PCA"] + (scal if use_e else [])), rajasthan_loo_auc=round(A_r, 2),
                               changsha_auc=f"{A_c:.2f} [{lo:.2f}, {hi:.2f}]")
                    if stage == 2:
                        rel_r = Pl >= a.p; ir = idx
                        gr = ptsr[ir][rel_r].sum() / (10 * Nr)
                        rel_c = Pc >= a.p; gc = ptsc[mc][rel_c].sum() / (10 * Nc)
                        row.update(raj_right=f"{(rel_r & (orr[ir] == 'right')).sum()}/{(orr[ir] == 'right').sum()}", raj_wrong=f"{(rel_r & (orr[ir] == 'wrong')).sum()}/{(orr[ir] == 'wrong').sum()}", raj_gain=f"{gr:+.3f}",
                                   chs_right=f"{(rel_c & (occ[mc] == 'right')).sum()}/{(occ[mc] == 'right').sum()}", chs_wrong=f"{(rel_c & (occ[mc] == 'wrong')).sum()}/{(occ[mc] == 'wrong').sum()}", chs_gain=f"{gc:+.3f}")
                    else:
                        best = max((np.where(Pl >= t, ptsr[idx], 0.0).sum() / (10 * Nr), t) for t in np.unique(Pl))
                        t1 = best[1]
                        s_c = np.where(Pc >= t1, ptsc[mc], 0.0).sum() / (10 * Nc)
                        row.update(t1=f"{t1:.2f}", raj_score=f"{best[0]:.3f}", chs_score=f"{s_c:.3f}",
                                   chs_wrong_answered=int(((Pc >= t1) & (occ[mc] == "wrong")).sum()), chs_answered=int((Pc >= t1).sum()))
                    rows.append(row)
        T = pd.DataFrame(rows)
        if stage == 1:
            ref = (f"Reference, stage-1 relgap <= 0.227 rule: Rajasthan {sr_rule:.3f}, Changsha {sc_rule:.3f}; "
                   f"relgap AUC right vs wrong: Rajasthan {auc(fr.relgap.values[fit_r], yr[fit_r]):.3f}, "
                   f"Changsha {auc(fc.relgap.values[okc & (occ != 'between')], (occ[okc & (occ != 'between')] == 'right').astype(int)):.3f}")
        else:
            ref = (f"Reference, stage 2 (Rajasthan-fitted thresholds): fine_margin > 0.146 OR rel14 > 0.232 gains Rajasthan +0.063, Changsha +0.024 "
                   f"(ceiling Changsha {ceil_c:+.3f}); refused frames Rajasthan {int(mr.sum())}, Changsha {int(mc.sum())}")
        print(f"\n### Stage {stage}\n{ref}\n\n" + R.md(T))
        out[stage] = (ref, T)
    Path(a.out + "_tables.md").write_text("\n".join(f"### Stage {s}\n{r}\n\n" + R.md(T) + "\n" for s, (r, T) in out.items()), encoding="utf-8")


if __name__ == "__main__":
    main()
