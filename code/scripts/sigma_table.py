"""Height x error-in-sigma table of a run, in the format of the earlier reports (rows = height band, % of frames;
within-sigma columns cumulative; > 8 sigma = wrong). One table answering every frame, one with the refusal rule.

    python scripts/sigma_table.py --pred pred.csv --meta meta.csv [--reject relgap --reject-thr 0.197] [--out table.md]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import BANDS, load  # noqa: E402
from ppt.search import reject  # noqa: E402


def table(f, use_rule):
    rows = []
    for lo, hi in BANDS + [(None, None)]:
        g = f if lo is None else f[(f.alt >= lo) & (f.alt < hi)]
        if not len(g):
            continue
        n = len(g)
        e = g.err_sigma.values
        ref = g.refused.values if use_rule else np.zeros(n, bool)
        pts = g.points.values if use_rule else g.points_all.values
        pc = lambda mask: 100 * (mask & ~ref).sum() / n  # noqa: E731
        rows.append({"Height (frames)": ("ALL" if lo is None else (f"{lo}-{hi:.0f} m" if hi < 1e8 else f">= {lo} m")) + f" ({n})",
                     "<=1s": pc(e <= 1), "1-2s": pc((e > 1) & (e <= 2)), "2-4s": pc((e > 2) & (e <= 4)),
                     "4-8s": pc((e > 4) & (e <= 8)), ">8s wrong": pc(e > 8),
                     **({"refused": 100 * ref.mean()} if use_rule else {}),
                     "within 2s": pc(e <= 2), "median err m": float(np.nanmedian(g.err_m[~ref])) if (~ref).any() else np.nan,
                     "score": pts.sum() / (10 * n)})
    return pd.DataFrame(rows)


def md(t):
    h = "| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n"
    return h + "\n".join("| " + " | ".join(str(r[c]) if c == t.columns[0] else (f"{r[c]:.3f}" if c == "score" else f"{r[c]:.1f}")
                                           for c in t.columns) + " |" for _, r in t.iterrows())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pred", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--reject", default=reject.DEFAULT_RULE, choices=reject.RULES)
    ap.add_argument("--reject-thr", type=float, default=None)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    f = load(a.pred, a.meta, a.reject, a.reject_thr)
    thr = reject.threshold(a.reject, a.reject_thr)
    txt = ("Sigma = sqrt(8^2 + (3*GSD)^2), GSD = max(alt,100)/fx. % of frames per row; points <=1s +10, <=2s +6, <=4s +3, "
           ">8s -20, refused 0.\n\n**Answering every frame**\n\n" + md(table(f, False)) +
           (f"\n\n**With the refusal rule ({a.reject} <= {thr:g}; refused frames score 0)**\n\n" + md(table(f, True))
            if a.reject != "off" else "") + "\n")
    print(txt)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
