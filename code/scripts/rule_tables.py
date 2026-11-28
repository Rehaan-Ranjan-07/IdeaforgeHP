"""Points table, sigma table and 2x2 table of the relgap refusal rule for one dataset (any height range).

    python scripts/rule_tables.py --name "Name" --pred runs/<run_folder>/pred.csv --meta <meta.csv> --group alt
    python scripts/rule_tables.py --name "Rajasthan 500-2000 m" --edges 500,800,1200,1600,2000 \
        --per-frame runs/rajasthan_108_500_800_this_folder/evaluation/per_frame.csv,runs/rajasthan_182_this_folder/evaluation/per_frame.csv

Input is either --pred + --meta (comma-separated lists; the refusal statistic is re-computed from the logged coarse scores
`cands`, so any threshold can be tried without a new run) or --per-frame (CSV written by scripts/evaluate.py --out-dir).
Rows are height bands: --edges a,b,c (half-open bands) or --group alt (one row per flying height in the data).
Scoring as in the problem statement: sigma = sqrt(8^2 + (3 GSD)^2), GSD = max(alt,100)/fx; error <= 1/2/4/8 sigma ->
+10/+6/+3/0, > 8 sigma -> -20 ("wrong"), refused -> 0; score = points / (10 x frames). "Right" = error <= 2 sigma.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import auc, load, youden  # noqa: E402

PTS = {"<=1s": 10, "1-2s": 6, "2-4s": 3, "4-8s": 0, ">8s": -20}


def get_frames(a):
    if a.per_frame:
        f = pd.concat([pd.read_csv(p) for p in a.per_frame.split(",")], ignore_index=True)
    else:
        f = pd.concat([load(p, m, "relgap", a.thr) for p, m in zip(a.pred.split(","), a.meta.split(","))], ignore_index=True)
    f = f[(f.alt >= a.min_alt) & (f.alt < a.max_alt)].reset_index(drop=True)
    f["ref"] = (f["stat"] <= a.thr).values
    x = f.err_sigma.values
    f["cat"] = np.select([x <= 1, x <= 2, x <= 4, x <= 8], list(PTS)[:4], ">8s")
    return f


def groups(f, a):
    if a.group == "alt":
        out = [(f"{v:.0f} m", f[f.alt.round() == v]) for v in sorted(f.alt.round().unique())]
    else:
        e = [float(v) for v in a.edges.split(",")]
        out = [(f"{lo:.0f}-{hi:.0f} m", f[(f.alt >= lo) & (f.alt < hi)]) for lo, hi in zip(e[:-1], e[1:])]
    out = [(f"{n} ({len(g)})", g) for n, g in out if len(g)]
    return out + [(f"**All ({len(f)})**", f)]


def md(header, rows):
    return "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)


def score(g, ref=None):
    ref = np.zeros(len(g), bool) if ref is None else ref
    return np.where(ref, 0, g.cat.map(PTS)).sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--pred", default="")
    ap.add_argument("--meta", default="")
    ap.add_argument("--per-frame", default="")
    ap.add_argument("--thr", type=float, default=0.227)
    ap.add_argument("--min-alt", type=float, default=0)
    ap.add_argument("--max-alt", type=float, default=1e9)
    ap.add_argument("--group", default="edges", choices=("edges", "alt"))
    ap.add_argument("--edges", default="500,800,1200,1600,2000")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if not (a.per_frame or (a.pred and a.meta)):
        sys.exit("give --per-frame or --pred and --meta")
    f = get_frames(a)
    G = groups(f, a)
    n = len(f)
    L = [f"## {a.name}: {n} frames at {f.alt.min():.0f}-{f.alt.max():.0f} m, rule relgap <= {a.thr:g}\n"]

    # points table
    hdr = ["Outcome", "Points"] + [g[0] for g in G]
    rows = []
    for c, p in PTS.items():
        rows.append([c.replace("<=", "≤").replace("s", "σ"), f"{p:+d}" if p else "0"] +
                    [f"{(g.cat == c).sum()} → {((g.cat == c) & ~g.ref).sum()}" for _, g in G])
    rows.append(["Refused", "0"] + [f"0 → {int(g.ref.sum())}" for _, g in G])
    rows.append(["**Points**", ""] + [f"{score(g)} → {score(g, g.ref.values)}" for _, g in G])
    rows.append(["**Score**", ""] + [f"{score(g)/(10*len(g)):.3f} → {score(g, g.ref.values)/(10*len(g)):.3f}" for _, g in G])
    rows.append(["Best possible (refuse exactly the wrong)", ""] +
                [f"{np.where(g.cat == '>8s', 0, g.cat.map(PTS)).sum()/(10*len(g)):.3f}" for _, g in G])
    L.append("### Points table (frames before the rule → after the rule)\n\n" + md(hdr, rows))

    # sigma tables
    for use in (True, False):
        rows = []
        for name, g in G:
            m = len(g); e = g.err_sigma.values
            ref = g.ref.values if use else np.zeros(m, bool)
            pc = lambda mask: f"{100 * (mask & ~ref).sum() / m:.1f}"  # noqa: E731
            keep = ~ref & (e <= 8)
            med = f"{np.median(g.err_m.values[keep]):.1f} m" if keep.any() else "-"
            row = [name, pc(e <= 1), pc((e > 1) & (e <= 2)), pc((e > 2) & (e <= 4)), pc((e > 4) & (e <= 8)), pc(e > 8)]
            if use:
                row.append(f"{100 * ref.mean():.1f} ({int(ref.sum())})")
            row += [pc(e <= 2), med, f"{score(g, ref) / (10 * m):.3f}"]
            rows.append(row)
        hdr = ["Height (frames)", "≤1σ", "1–2σ", "2–4σ", "4–8σ", ">8σ wrong"] + (["Refused (n)"] if use else []) + ["Within 2σ", "Median error", "Score"]
        L.append(f"### Sigma table, {'with the rule (refused frames score 0)' if use else 'answering every frame (no rule)'} (% of the frames in each band)\n\n" + md(hdr, rows))

    # 2x2
    rows = []
    for name, g in G:
        r, w = g.err_sigma <= 2, g.err_sigma > 8
        mid = ~r & ~w
        rows.append([name, int((r & g.ref).sum()), int((r & ~g.ref).sum()), int((w & g.ref).sum()), int((w & ~g.ref).sum()),
                     f"{int((mid & g.ref).sum())} / {int((mid & ~g.ref).sum())}",
                     f"{100 * (r & ~g.ref).sum() / max((~g.ref).sum(), 1):.1f}%"])
    L.append("### 2×2 table by height band\n\n" + md(["Height (frames)", "Right refused", "Right answered", "Wrong refused",
                                                      "Wrong answered", "2–8σ refused / answered", "Right share of answered"], rows))
    r, w = (f.err_sigma <= 2).values, (f.err_sigma > 8).values
    mid = ~r & ~w
    ref = f.ref.values
    L.append("### 2×2 table, all frames\n\n" + md(["", "Refused", "Answered", "Total"], [
        ["**Right (≤ 2σ)**", int((r & ref).sum()), int((r & ~ref).sum()), int(r.sum())],
        ["**Wrong (> 8σ)**", int((w & ref).sum()), int((w & ~ref).sum()), int(w.sum())],
        ["2–8σ (not in the 2×2)", int((mid & ref).sum()), int((mid & ~ref).sum()), int(mid.sum())]]) +
        f"\n\nWrong frames caught {int((w & ref).sum())}/{int(w.sum())} = {100 * (w & ref).sum() / max(w.sum(), 1):.1f}%; "
        f"right frames refused {int((r & ref).sum())}/{int(r.sum())} = {100 * (r & ref).sum() / max(r.sum(), 1):.1f}%.")

    # separation
    s = f.stat.values
    j, t, tpr, fpr = youden(s, r, w)
    sc_y = np.where(s <= t, 0, f.points_all.values).sum() / (10 * n) if np.isfinite(t) else float("nan")
    wrong_ans = f[w & ~ref]
    L.append(f"### Separation\n\nAUC right vs wrong {auc(s, r, w):.3f}; relgap median wrong {np.median(s[w]) if w.any() else float('nan'):.3f}, "
             f"right {np.median(s[r]):.3f}; Youden's J {j:.3f} at relgap {t:.3f} (refuses {100 * tpr:.0f}% of wrong, {100 * fpr:.0f}% of right; "
             f"score {sc_y:.3f}, in-sample). Wrong answers still submitted: {len(wrong_ans)}"
             + (f" (relgap {', '.join(f'{v:.2f}' for v in np.sort(wrong_ans.stat.values))}; at {', '.join(f'{v:.0f}' for v in wrong_ans.alt.values)} m)." if len(wrong_ans) else "."))
    txt = "\n\n".join(L) + "\n"
    print(txt)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
