"""Statistical feasibility of the stage-2 release (right vs wrong inside the refused zone), with bootstrap confidence intervals.

    python scripts/stage2_stats.py [--boot 3000]

For each dataset and each score: AUC (stratified bootstrap 95% CI). For each fixed rule (thresholds fitted on Rajasthan only):
how many right / wrong frames it releases, precision among released (right / (right + wrong)), the break-even precision
(a wrong release costs 20, a right one wins about 6-10), net points and score gain with bootstrap CI over the refused frames,
and the share of the possible gain captured (ceiling = every right or in-between refused frame answered, no wrong one).
Frames are resampled independently (frames of one photo / sequence are correlated, so the real intervals are wider).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refused_zone_properties as R  # noqa: E402
from refused_zone_plane import logreg, prob  # noqa: E402

NAMES = ["Rajasthan 182 (this pipeline)", "Changsha 360", "Netherlands 874"]
RULES = {
    "fine_margin > 0.146": lambda z: z.fine_margin.values > 0.146,
    "rel14 > 0.232": lambda z: z.rel14.values > 0.232,
    "fine_margin > 0.146 OR rel14 > 0.232": lambda z: (z.fine_margin.values > 0.146) | (z.rel14.values > 0.232),
    "relgap > 0.115": lambda z: z.relgap.values > 0.115,
}


def auc_fast(x, y):
    """AUC of x for y==1 vs y==0 (ties 0.5)."""
    a, b = x[y == 1], x[y == 0]
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return ((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--boot", type=int, default=3000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    D = {n: R.build(n) for n in NAMES}
    zf = D[NAMES[0]][D[NAMES[0]].refused].reset_index(drop=True)
    cols = ["relgap", "rel14", "fine_margin"]
    mu, sd = zf[cols].values.mean(0), zf[cols].values.std(0)
    keep = (zf.outcome != "between").values
    w = logreg(((zf[cols].values - mu) / sd)[keep], (zf.outcome == "right").values[keep].astype(float))
    out = []

    def emit(t):
        print(t); out.append(t)

    # 1. AUC with CI
    rows = []
    for sc in ["relgap", "rel14", "fine_margin", "neg_crop_sig", "plane(relgap,rel14,fine_margin)"]:
        r = [sc]
        for n in NAMES:
            f = D[n]; z = f[f.refused].reset_index(drop=True)
            z["plane(relgap,rel14,fine_margin)"] = prob(w, np.nan_to_num((z[cols].values - mu) / sd))
            m = (z.outcome != "between").values
            x = z[sc].values[m]; y = (z.outcome.values[m] == "right").astype(int)
            A = auc_fast(x, y)
            i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
            bs = []
            for _ in range(a.boot):
                s = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
                bs.append(auc_fast(x[s], y[s]))
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            star = "*" if (sc.startswith("plane") and n == NAMES[0]) else ""
            r.append(f"{A:.2f} [{lo:.2f}, {hi:.2f}]{star}")
        rows.append(r)
    emit("### 1. AUC right vs wrong inside the refused zone, 95% bootstrap CI (* = in-sample, plane fitted on this set)\n\n"
         + R.md(pd.DataFrame(rows, columns=["Score"] + NAMES)))

    # 2. rules
    rows = []
    for rn, fn in RULES.items():
        for n in NAMES:
            f = D[n]; z = f[f.refused].reset_index(drop=True); N = len(f)
            o = z.outcome.values; pts = z.points_all.values
            rel = fn(z)
            ceil_pts = pts[o != "wrong"].sum()
            def stats(idx):
                m = rel[idx]; oo = o[idx]; pp = pts[idx]
                r, wr = (m & (oo == "right")).sum(), (m & (oo == "wrong")).sum()
                prec = r / (r + wr) if r + wr else np.nan
                return r, wr, prec, pp[m].sum(), pp[oo != "wrong"].sum()
            r, wr, prec, net, cp = stats(np.arange(len(z)))
            B = []
            for _ in range(a.boot):
                idx = rng.integers(0, len(z), len(z))
                rb, wb, pb, nb, cb = stats(idx)
                B.append((pb, nb / (10 * N), nb / cb if cb else np.nan))
            B = np.array(B, float)
            plo, phi = np.nanpercentile(B[:, 0], [2.5, 97.5]); glo, ghi = np.nanpercentile(B[:, 1], [2.5, 97.5])
            share_pos = (B[:, 1] > 0).mean()
            rows.append([rn, n, f"{r}/{(o=='right').sum()}", f"{wr}/{(o=='wrong').sum()}", f"{prec:.2f} [{plo:.2f}, {phi:.2f}]" if np.isfinite(prec) else "-",
                         f"{net/(10*N):+.3f} [{glo:+.3f}, {ghi:+.3f}]", f"{100*net/ceil_pts:.0f}%", f"{100*share_pos:.0f}%"])
    emit("\n### 2. Fixed rules (thresholds fitted on Rajasthan only): what they release and what it is worth\n\n"
         "Break-even precision: a release must be right about 67% of the time to pay when it wins +10, about 77% when it wins +6.\n\n"
         + R.md(pd.DataFrame(rows, columns=["Rule", "Dataset", "Right released", "Wrong released", "Precision [95% CI]", "Score gain [95% CI]", "Share of ceiling", "P(gain>0) bootstrap"])))

    # 3. oracle threshold headroom for the single scores
    rows = []
    for sc, sign in [("relgap", 1), ("fine_margin", 1), ("rel14", 1)]:
        for n in NAMES:
            f = D[n]; z = f[f.refused].reset_index(drop=True); N = len(f)
            pts = z.points_all.values; v = z[sc].values
            best = max((pts[v > t].sum(), t) for t in np.unique(v[np.isfinite(v)]))
            ceil = pts[z.outcome.values != "wrong"].sum()
            rows.append([sc, n, f"{best[1]:.3f}", f"{best[0]/(10*N):+.3f}", f"{ceil/(10*N):+.3f}"])
    emit("\n### 3. Headroom: best single threshold chosen on each dataset itself (oracle, in-sample) vs the ceiling\n\n"
         + R.md(pd.DataFrame(rows, columns=["Score", "Dataset", "Oracle threshold", "Oracle gain", "Ceiling"])))
    if a.out:
        Path(a.out).write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
