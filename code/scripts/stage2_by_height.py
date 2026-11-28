"""Height x error-in-sigma distribution and score per height band, stage 1 only vs after the stage-2 release.

    python scripts/stage2_by_height.py [--out reports/stage2_by_height.png] [--fm 0.146] [--r14 0.232]

Stage 2 (see stage2_matrix.py): release a refused frame if fine_margin > fm OR rel14 > r14 (thresholds fitted on Rajasthan only).
Changsha: frames below 1700 m only. Refused frames score 0; a released frame scores its would-be answer's points.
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

NAMES = ["Rajasthan 182 (this pipeline)", "Changsha 360", "Netherlands 874"]
EDGES = [0, 800, 1200, 1600, 2000, 1e9]
CLS = [("<=1s", "#1a9850"), ("1-2s", "#a6d96a"), ("2-4s", "#fee08b"), ("4-8s", "#fdae61"), (">8s wrong", "#d73027"), ("refused", "#9e9e9e")]


def classes(f, ref):
    e = f.err_sigma.values
    out = np.full(len(f), "", object)
    out[e <= 1] = "<=1s"; out[(e > 1) & (e <= 2)] = "1-2s"; out[(e > 2) & (e <= 4)] = "2-4s"; out[(e > 4) & (e <= 8)] = "4-8s"; out[e > 8] = ">8s wrong"
    out[ref] = "refused"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="reports/stage2_by_height.png")
    ap.add_argument("--fm", type=float, default=0.146)
    ap.add_argument("--r14", type=float, default=0.232)
    a = ap.parse_args()
    fig, axs = plt.subplots(2, 3, figsize=(18, 9), gridspec_kw=dict(height_ratios=[1.5, 1]))
    rows = []
    for j, n in enumerate(NAMES):
        f = R.build(n)
        rel = f.refused.values & ((f.fine_margin.values > a.fm) | (f.rel14.values > a.r14))
        ref0, ref1 = f.refused.values, f.refused.values & ~rel
        c0, c1 = classes(f, ref0), classes(f, ref1)
        p0 = np.where(ref0, 0.0, f.points_all.values); p1 = np.where(ref1, 0.0, f.points_all.values)
        band = pd.cut(f.alt, EDGES, right=False)
        bands = [b for b in band.cat.categories if (band == b).any()]
        ax = axs[0, j]; w = .38
        for k, b in enumerate(bands):
            m = (band == b).values; nb = m.sum()
            for off, c, tag in ((-w / 2 - .01, c0, "S1"), (w / 2 + .01, c1, "S2")):
                bottom = 0
                for lab, colr in CLS:
                    v = 100 * (c[m] == lab).sum() / nb
                    ax.bar(k + off, v, w, bottom=bottom, color=colr, edgecolor="white", lw=.5, label=lab if (k == 0 and tag == "S1") else None)
                    if v >= 6: ax.text(k + off, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=7)
                    bottom += v
                ax.text(k + off, 101, tag, ha="center", fontsize=7)
            lo, hi = int(b.left), b.right
            rows.append(dict(dataset=n, band=f"{lo}-{int(hi)} m" if hi < 1e8 else f">= {lo} m", frames=int(nb),
                             **{f"S1 {lab}": round(100 * (c0[m] == lab).sum() / nb, 1) for lab, _ in CLS},
                             **{f"S2 {lab}": round(100 * (c1[m] == lab).sum() / nb, 1) for lab, _ in CLS},
                             released=int((rel & m).sum()), released_wrong=int((rel & m & (f.outcome.values == "wrong")).sum()),
                             score_S1=round(p0[m].sum() / (10 * nb), 3), score_S2=round(p1[m].sum() / (10 * nb), 3)))
        ax.set_xticks(range(len(bands))); ax.set_xticklabels([f"{int(b.left)}-{int(b.right)} m\n({int((band == b).sum())} fr.)" if b.right < 1e8 else f">= {int(b.left)} m\n({int((band == b).sum())} fr.)" for b in bands], fontsize=8)
        ax.set_ylim(0, 106); ax.set_ylabel("% of frames in band"); ax.set_title(f"{n}: error in sigma, stage 1 (S1) vs after stage 2 (S2)", fontsize=10, loc="left")
        if j == 0: ax.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.42))
        ax2 = axs[1, j]
        s0 = [p0[(band == b).values].sum() / (10 * (band == b).sum()) for b in bands]
        s1 = [p1[(band == b).values].sum() / (10 * (band == b).sum()) for b in bands]
        x = np.arange(len(bands))
        ax2.bar(x - .2, s0, .38, color="#9e9e9e", label="stage 1 only"); ax2.bar(x + .2, s1, .38, color="#2c7fb8", label="after stage 2")
        for xi, u, v in zip(x, s0, s1):
            ax2.text(xi - .2, u + .01, f"{u:.2f}", ha="center", fontsize=8); ax2.text(xi + .2, v + .01, f"{v:.2f}\n({v - u:+.2f})", ha="center", fontsize=8)
        ax2.set_xticks(x); ax2.set_xticklabels([f"{int(b.left)}-{int(b.right)} m" if b.right < 1e8 else f">= {int(b.left)} m" for b in bands], fontsize=8)
        ax2.set_ylabel("score (points / 10 / frame)"); ax2.set_ylim(min(0, min(s0 + s1)) - .05, max(s0 + s1) + .18); ax2.axhline(0, color="k", lw=.6)
        if j == 0: ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out, dpi=120)
    T = pd.DataFrame(rows)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(T.to_string(index=False))
    T.to_csv(Path(a.out).with_suffix(".csv"), index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
