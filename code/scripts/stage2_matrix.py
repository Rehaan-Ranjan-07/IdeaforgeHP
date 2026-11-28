"""2x2 frequency matrices (right/wrong x refused/answered) before and after the second-stage release of refused frames.

    python scripts/stage2_matrix.py [--out reports/stage2_matrix.png] [--fm 0.146] [--r14 0.232]

Stage 1 = refusal rule relgap = (s1-s2)/s1 <= 0.227 (as now).
Stage 2 = a refused frame is released (answered with the would-be answer) if
    fine_margin = (f1 - max(f2,f3,f4)) / f1  > 0.146     (f_i = fine score of the i-th best COARSE peak, top-4 precise check)
 OR rel14       = (s1 - s4) / s1             > 0.232     (s_i = coarse scores)
Thresholds were fitted on Rajasthan 182 (this pipeline) only and are applied unchanged to the other sets.
Changsha: frames below 1700 m only. Right = error <= 2 sigma, wrong = > 8 sigma; 2-8 sigma frames are not in the matrix.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refused_zone_properties as R  # noqa: E402

NAMES = ["Rajasthan 182 (this pipeline)", "Changsha 360", "Netherlands 874"]


def cell(ax, r, c, n, tot, shade, big=True):
    ax.add_patch(plt.Rectangle((c, 1 - r), 1, 1, fc=plt.cm.Blues(shade), ec="#e8602c" if (r, c) in ((0, 0), (1, 1)) else "white", lw=2.5))
    dark = shade > .55
    ax.text(c + .5, 1 - r + .58, str(n), ha="center", va="center", fontsize=20, fontweight="bold", color="white" if dark else "black")
    ax.text(c + .5, 1 - r + .22, f"{100 * n / tot:.0f}% of row" if tot else "", ha="center", va="center", fontsize=9, color="white" if dark else "#444")


def draw(ax, f, release, title):
    z = f.outcome.values; ref = f.refused.values & ~release
    rt, wr = z == "right", z == "wrong"
    M = np.array([[(rt & ref).sum(), (rt & ~ref).sum()], [(wr & ref).sum(), (wr & ~ref).sum()]])
    tot = M.sum(1)
    for r in (0, 1):
        for c in (0, 1):
            cell(ax, r, c, int(M[r, c]), tot[r], .08 + .85 * M[r, c] / max(M.max(), 1) ** 1.0 if M[r, c] else .04)
    ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.set_aspect("auto"); ax.axis("off")
    ax.set_title(title, fontsize=10, loc="left", fontweight="bold")
    ax.text(.5, -.08, "refused (flagged)", ha="center", fontsize=9); ax.text(1.5, -.08, "answered", ha="center", fontsize=9)
    ax.text(-.04, 1.5, "right one wins\n(<= 2 sigma)", ha="right", va="center", fontsize=9)
    ax.text(-.04, .5, "right one loses\n(> 8 sigma)", ha="right", va="center", fontsize=9)
    pts = np.where(ref, 0.0, f.points_all.values).sum() / (10 * len(f))
    return M, pts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="reports/stage2_matrix.png")
    ap.add_argument("--fm", type=float, default=0.146)
    ap.add_argument("--r14", type=float, default=0.232)
    a = ap.parse_args()
    fig, axs = plt.subplots(2, 3, figsize=(17, 8.2))
    for j, n in enumerate(NAMES):
        f = R.build(n)
        rel = (f.refused.values & ((f.fine_margin.values > a.fm) | (f.rel14.values > a.r14)))
        M0, s0 = draw(axs[0, j], f, np.zeros(len(f), bool), f"{n}: stage 1 only (relgap <= 0.227), score {0:.3f}".replace("0.000", f"{0:.3f}"))
        axs[0, j].set_title(f"{n}\nstage 1 only: relgap <= 0.227   score {s0:.3f}", fontsize=10, loc="left", fontweight="bold")
        M1, s1 = draw(axs[1, j], f, rel, "")
        axs[1, j].set_title(f"after stage 2 (fine_margin > {a.fm} OR\nrel14 > {a.r14} released)   score {s1:.3f}", fontsize=10, loc="left", fontweight="bold")
        b = f.outcome.values == "between"
        print(f"{n:32s} frames {len(f)}  stage1 score {s0:.3f} -> {s1:.3f} ({s1 - s0:+.3f}); released {rel.sum()} "
              f"(right {(rel & (f.outcome.values == 'right')).sum()}, between {(rel & b).sum()}, wrong {(rel & (f.outcome.values == 'wrong')).sum()})")
        print("   matrix stage 1 [[right refused, right answered],[wrong refused, wrong answered]]:", M0.tolist(), " after stage 2:", M1.tolist())
    fig.text(.01, .005, "Orange outline = cost cells (right answers refused, wrong answers that still get through). Frames at 2-8 sigma are not in the matrix. "
             "Changsha: frames below 1700 m. Stage-2 thresholds fitted on Rajasthan only.", fontsize=8)
    fig.tight_layout(rect=(0, .02, 1, 1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=120)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
