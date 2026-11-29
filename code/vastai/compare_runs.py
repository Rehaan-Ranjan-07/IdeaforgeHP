"""Report over every finished run of vastai/run_all.sh: tile vs relgap per dataset.

    python vastai/compare_runs.py --results /workspace/results          (writes REPORT.md + report_*.csv there)

Each run folder <results>/<dataset>/<pipeline>/ holds pred.csv and run_info.json (meta csv, refusal rule). Per dataset:
  1. summary (score answering every frame / with the rule, refused, wrong answered, right refused, time, GPU)
  2. sigma tables (height x error in sigma), answering every frame and with the rule
  3. 2 x 2 per height: answered / refused x right (<= 2 sigma) / between / wrong (> 8 sigma)
  4. stage statistics: winner source, re-check actions, refinement, height sweep, tile consensus / relgap, timings
  5. tile vs relgap on the same frames: same answer, refused by one / both
Subsets that match earlier logs (Changsha 240 inside Changsha 360, Rajasthan 182 / 108 inside Rajasthan 290) get their
own summary rows. sigma = sqrt(8^2 + (3 max(alt,100)/fx)^2); points <= 1/2/4 sigma +10/+6/+3, <= 8 sigma 0, > 8 sigma -20,
refused 0; score = points / (10 x frames).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))
from evaluate import BANDS, load  # noqa: E402
from sigma_table import md, table  # noqa: E402

TEST_SETS = CODE.parent / "data" / "test_sets"
SUBSETS = {"changsha_360": [("changsha_240 (700-1500 m)", "changsha_240_700_1500m.csv")],
           "rajasthan_290": [("rajasthan_182 (800-2000 m)", "rajasthan_182_frames_800_2000m.csv"),
                             ("rajasthan_108 (500-800 m)", "rajasthan_108_frames_500_800m.csv")]}


def mdt(df):
    """Markdown table without extra packages."""
    cols = list(df.columns)
    fmt = lambda v: "" if (isinstance(v, float) and not np.isfinite(v)) else (f"{v:.4g}" if isinstance(v, float) else str(v))  # noqa: E731
    return "\n".join(["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)])


def runs(results: Path):
    out = []
    for info in sorted(results.glob("*/*/run_info.json")):
        ri = json.loads(info.read_text())
        pred = info.parent / "pred.csv"
        if pred.is_file():
            out.append(dict(ri, dir=info.parent, pred=pred))
    return out


def evaluated(r):
    """evaluate.load (error in sigma, points, refusal from the logged statistic) joined with the raw pred columns."""
    f = load(str(r["pred"]), str(r["meta"]), r["rule"], None)
    p = pd.read_csv(r["pred"])
    keep = [c for c in p.columns if c not in f.columns or c == "filename"]
    return f.merge(p[keep], on="filename", how="left")


def summary_row(name, pipe, f):
    n = len(f)
    e, ref = f.err_sigma.values, f.refused.values.astype(bool)
    right, wrong = e <= 2, e > 8
    st = f.status.astype(str).values if "status" in f else np.array([""] * n)
    return dict(dataset=name, pipeline=pipe, frames=n,
                no_match=int((st == "no_match").sum()),
                score_answer_all=round(f.points_all.sum() / (10 * n), 4), score_with_rule=round(f.points.sum() / (10 * n), 4),
                score_best_possible=round(np.where(wrong, 0.0, f.points_all).sum() / (10 * n), 4),
                answered=int((~ref).sum()), refused=int(ref.sum()), wrong_total=int(wrong.sum()),
                wrong_answered=int((~ref & wrong).sum()), wrong_refused=int((ref & wrong).sum()),
                right_total=int(right.sum()), right_refused=int((ref & right).sum()),
                le1_answered_pct=round(100 * (~ref & (e <= 1)).mean(), 1),
                median_err_m_answered=round(float(np.nanmedian(f.err_m[~ref])), 1) if (~ref).any() else np.nan,
                median_s_per_frame=round(float(np.nanmedian(f.wall_s)), 2) if "wall_s" in f else np.nan,
                total_hours=round(float(np.nansum(f.wall_s)) / 3600, 2) if "wall_s" in f else np.nan,
                gpu_peak_mb_max=round(float(np.nanmax(f.gpu_peak_mb)), 0) if "gpu_peak_mb" in f and f.gpu_peak_mb.notna().any()
                else np.nan)


def two_by_two(f):
    rows = []
    for lo, hi in BANDS + [(None, None)]:
        g = f if lo is None else f[(f.alt >= lo) & (f.alt < hi)]
        if not len(g):
            continue
        r, e = g.refused.values.astype(bool), g.err_sigma.values
        rows.append({"height": ("ALL" if lo is None else (f"{lo}-{hi:.0f} m" if hi < 1e8 else f">= {lo} m")) + f" ({len(g)})",
                     "answered right": int((~r & (e <= 2)).sum()), "answered 2-8s": int((~r & (e > 2) & (e <= 8)).sum()),
                     "answered WRONG": int((~r & (e > 8)).sum()), "refused right": int((r & (e <= 2)).sum()),
                     "refused 2-8s": int((r & (e > 2) & (e <= 8)).sum()), "refused wrong": int((r & (e > 8)).sum())})
    return pd.DataFrame(rows)


def q(x, ps=(10, 50, 90)):
    x = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
    return "n/a" if x.empty else " / ".join(f"{np.percentile(x, p):.3g}" for p in ps)


def stage_stats(f, rule):
    right, wrong = f.err_sigma <= 2, f.err_sigma > 8
    L = []
    vc = lambda c: (", ".join(f"{k}: {v}" for k, v in f[c].fillna("n/a").astype(str).value_counts().items())  # noqa: E731
                    if c in f else "n/a")
    L.append(f"- decided_by: {vc('decided_by')}")
    L.append(f"- winner source (candidate = rank 1 kept, recheck = moved by the +-250 m re-check): {vc('winner_source')}")
    L.append(f"- re-check action: {vc('recheck_action')}")
    if "recheck_dist_m" in f:
        L.append(f"- re-check best spot distance from the winner, m (p10 / p50 / p90): {q(f.recheck_dist_m)}")
    if "refine_accepted" in f:
        acc = pd.to_numeric(f.refine_accepted, errors="coerce")
        rfd = pd.to_numeric(f.refine_refined, errors="coerce")
        L.append(f"- refinement: accepted {int((acc == 1).sum())} / {int(acc.notna().sum())}, tilt changed (refined) "
                 f"{int((rfd == 1).sum())}; shift m {q(f.refine_shift_m)}; blocks {q(f.refine_n_blocks)}; "
                 f"tilt change deg {q(f.refine_dev_deg)}")
    if "height_T" in f and pd.to_numeric(f.height_T, errors="coerce").notna().any():
        L.append(f"- height sweep chosen T (C): {vc('height_T')}; altitude factor {q(f.height_f)}")
    if rule == "tile" and "tile_cons" in f:
        L.append(f"- tile consensus (p10 / p50 / p90): right {q(f.tile_cons[right])} | wrong {q(f.tile_cons[wrong])}; "
                 f"tiles matched {q(f.tile_n)}")
    if "relgap_stat" in f:
        L.append(f"- relgap (s1-s2)/s1 (p10 / p50 / p90): right {q(f.relgap_stat[right])} | wrong {q(f.relgap_stat[wrong])}")
    if "score" in f:
        L.append(f"- fine score of the answer: right {q(f.score[right])} | wrong {q(f.score[wrong])}")
    t = [c for c in ("wall_s", "t_map", "t_feat", "t_coarse", "t_fine", "t_height", "t_tile") if c in f]
    L.append("- time per frame, s (p10 / p50 / p90): " + "; ".join(f"{c} {q(f[c])}" for c in t))
    if "gpu_peak_mb" in f:
        L.append(f"- GPU peak MB per frame: {q(f.gpu_peak_mb)}")
    return "\n".join(L)


def agreement(a, b, name_a, name_b):
    m = a[["filename", "err_m", "sigma", "refused", "lat_answer", "lon_answer"]].merge(
        b[["filename", "err_m", "refused", "lat_answer", "lon_answer"]], on="filename", suffixes=("_a", "_b"))
    if m.empty:
        return "no common frames"
    la, lo = np.radians(m.lat_answer_a.astype(float)), np.radians(m.lon_answer_a.astype(float))
    lb, lob = np.radians(m.lat_answer_b.astype(float)), np.radians(m.lon_answer_b.astype(float))
    h = np.sin((lb - la) / 2) ** 2 + np.cos(la) * np.cos(lb) * np.sin((lob - lo) / 2) ** 2
    d = 2 * 6371008.8 * np.arcsin(np.sqrt(h))
    ra, rb = m.refused_a.astype(bool), m.refused_b.astype(bool)
    return (f"{len(m)} common frames: same answer (within 1 sigma) {int((d <= m.sigma).sum())}, differ > 8 sigma "
            f"{int((d > 8 * m.sigma).sum())}; refused by both {int((ra & rb).sum())}, only {name_a} {int((ra & ~rb).sum())}, "
            f"only {name_b} {int((~ra & rb).sum())}; answer-distance m {q(d)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    res = Path(a.results)
    R = runs(res)
    if not R:
        sys.exit(f"no finished runs under {res}")
    L = ["# vast.ai runs: tile vs relgap", "", __doc__.split("\n\n", 1)[1].strip(), ""]
    summ, by_ds = [], {}
    for r in R:
        f = evaluated(r)
        by_ds.setdefault(r["dataset"], {})[r["pipeline"]] = (r, f)
        summ.append(summary_row(r["dataset"], r["pipeline"], f))
        for sub, csv in SUBSETS.get(r["dataset"], []):
            if (TEST_SETS / csv).is_file():
                names = set(pd.read_csv(TEST_SETS / csv).filename)
                g = f[f.filename.isin(names)]
                if len(g):
                    summ.append(summary_row(sub, r["pipeline"], g))
    S = pd.DataFrame(summ)
    S.to_csv(res / "report_summary.csv", index=False)
    L += ["## Summary (all datasets, including subsets that match earlier logs)", "", mdt(S), ""]
    for ds, pipes in by_ds.items():
        L += [f"## {ds}", ""]
        for pipe, (r, f) in pipes.items():
            L += [f"### {ds} / {pipe}  (rule {r['rule']}; run {r.get('started', '?')} -> {r.get('finished', '?')})", "",
                  "**Answering every frame**", "", md(table(f, False)), "",
                  f"**With the refusal rule ({r['rule']})**", "", md(table(f, True)), "",
                  "**2 x 2 per height (counts)**", "", mdt(two_by_two(f)), "",
                  "**Stage statistics**", "", stage_stats(f, r["rule"]), ""]
            two_by_two(f).to_csv(r["dir"] / "two_by_two.csv", index=False)
            table(f, False).to_csv(r["dir"] / "sigma_answer_all.csv", index=False)
            table(f, True).to_csv(r["dir"] / "sigma_with_rule.csv", index=False)
            f.to_csv(r["dir"] / "per_frame_evaluated.csv", index=False)
        if "tile" in pipes and "relgap" in pipes:
            L += ["### tile vs relgap on the same frames", "", agreement(pipes["tile"][1], pipes["relgap"][1], "tile", "relgap"), ""]
    (res / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(S.to_string(index=False))
    print(f"\nwrote {res / 'REPORT.md'}, {res / 'report_summary.csv'} and per-run csvs")


if __name__ == "__main__":
    main()
