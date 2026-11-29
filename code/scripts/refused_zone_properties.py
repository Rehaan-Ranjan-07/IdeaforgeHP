"""Which score statistics separate the RIGHT frames from the WRONG frames inside the refused zone (relgap <= 0.227)?

Find on Rajasthan 182 (this pipeline: sobel5, top 4), apply the thresholds unchanged to Changsha 360 and Netherlands 874
(base CFOG, 16 candidates, logged answers) and to the same Rajasthan frames as run by the base CFOG (a robustness row).

    python scripts/refused_zone_properties.py [--out reports/refused_zone_properties_tables.md] [--no-loo]

Everything is computed from the logs in runs/ (`cands` column: [lat, lon, coarse score, fine score, crop m] per coarse
peak). Statistics use only the best 4 coarse peaks (s1 >= s2 >= s3 >= s4) and their fine scores f1..f4 (same order).
"Right" = answer within 2 sigma, "wrong" = more than 8 sigma, "between" = 2-8 sigma (not in the AUCs). A refused frame that is
released is answered with the pipeline's would-be answer, so releasing a wrong frame costs 20 points and a right frame wins
10 / 6 / 3: the gain is points / (10 x frames of the whole dataset), on top of the score with the refusal rule.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import load  # noqa: E402

RUNS = ROOT / "runs"
SETS = {
    "Rajasthan 182 (this pipeline)": (RUNS / "rajasthan_182_this_folder/pred.csv", ROOT / "test_sets/rajasthan_182_frames_800_2000m.csv"),
    "Changsha 360": (RUNS / "rejection_rule/data/changsha_360/pred.csv", RUNS / "rejection_rule/data/changsha_360/meta.csv"),
    "Netherlands 874": (RUNS / "rejection_rule/data/netherlands/pred.csv", RUNS / "rejection_rule/data/netherlands/meta.csv"),
    "Rajasthan 182 (base CFOG, 16 cand.)": (RUNS / "rejection_rule/data/rajasthan_182/pred.csv", RUNS / "rejection_rule/data/rajasthan_182/meta.csv"),
}
FIT = "Rajasthan 182 (this pipeline)"
MAX_ALT = {"Changsha 360": 1700}                              # use frames below this altitude only


def cands_arr(s):
    try:
        return np.asarray(json.loads(s), float).reshape(-1, 5)
    except (TypeError, ValueError):
        return np.zeros((0, 5))


def build(name):
    pred, meta = SETS[name]
    f = load(pred, meta, "relgap", None)
    p = pd.read_csv(pred)
    f = f.drop(columns=[c for c in ("s1", "s2") if c in f]).merge(
        p[["filename", "cands"] + [c for c in ("crop_m",) if c in p]], on="filename")
    if name in MAX_ALT:                                     # Changsha: frames from 1700 m up are repetitive / partial -> dropped
        f = f[f.alt < MAX_ALT[name]].reset_index(drop=True)
    rows = []
    for c in f.cands:
        c = cands_arr(c)
        c = c[np.argsort(-c[:, 2], kind="stable")] if len(c) else c
        r = {}
        for i in range(4):
            r[f"s{i + 1}"] = c[i, 2] if len(c) > i else np.nan
            r[f"f{i + 1}"] = c[i, 3] if len(c) > i and np.isfinite(c[i, 3]) else np.nan
        rows.append(r)
    f = pd.concat([f.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    S = f[["s1", "s2", "s3", "s4"]].values
    F = f[["f1", "f2", "f3", "f4"]].values
    f["relgap"] = f.stat
    f["rel14"] = (f.s1 - f.s4) / f.s1                      # s1 against the 4th coarse peak
    f["z1"] = (f.s1 - S[:, 1:].mean(1)) / S[:, 1:].std(1, ddof=1)
    f["fine_margin"] = (f.f1 - np.nanmax(F[:, 1:], 1)) / f.f1   # fine score of the best coarse peak vs best fine of the others
    f["crop_sig"] = f.crop_m / f.sigma                      # crop spread of the answer in sigma
    f["neg_crop_sig"] = -f.crop_sig
    f["outcome"] = np.select([f.err_sigma <= 2, f.err_sigma > 8], ["right", "wrong"], "between")
    return f


def auc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not len(a) or not len(b):
        return np.nan
    return float(((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b)))


def counts(f, m):
    z = f[f.refused].reset_index(drop=True)
    o = z.outcome.values
    pts = z.points_all.values
    return dict(rel=int(m.sum()), R=int((m & (o == "right")).sum()), B=int((m & (o == "between")).sum()), W=int((m & (o == "wrong")).sum()),
                zR=int((o == "right").sum()), zW=int((o == "wrong").sum()), gain=pts[m].sum() / (10 * len(f)),
                ceil=pts[o != "wrong"].sum() / (10 * len(f)))


def release(z, spec, mode="AND"):
    ms = [(z[c].values > t) for c, t in spec]
    return np.logical_and.reduce(ms) if mode == "AND" else np.logical_or.reduce(ms)


def fit_spec(z, cols, mode="AND"):
    """Thresholds (grid of quantiles of the zone) maximising points; ties -> fewer wrong, fewer released. Vectorised."""
    X = [z[c].values for c in cols]
    pts, wrong = z.points_all.values, (z.outcome.values == "wrong")
    grids = [np.unique(np.quantile(x[np.isfinite(x)], np.linspace(0, .95, 20))) for x in X]
    best, arg = None, None
    comb = np.logical_and if mode == "AND" else np.logical_or
    for ts in itertools.product(*grids):
        m = comb.reduce([x > t for x, t in zip(X, ts)])
        key = (pts[m].sum(), -(m & wrong).sum(), -m.sum())
        if best is None or key > best:
            best, arg = key, ts
    return list(zip(cols, arg))


def md(df):
    return "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n" + "\n".join(
        "| " + " | ".join(str(v) for v in r) + " |" for r in df.values)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="")
    ap.add_argument("--no-loo", action="store_true", help="skip the leave-one-out check on Rajasthan (faster)")
    a = ap.parse_args()
    D = {n: build(n) for n in SETS}
    out = []

    def emit(t):
        print(t)
        out.append(t)

    # 1. zone population
    rows = []
    for n, f in D.items():
        z = f[f.refused]
        rows.append([n, len(f), len(z), int((z.outcome == "right").sum()), int((z.outcome == "between").sum()), int((z.outcome == "wrong").sum())])
    emit("### 1. The refused zone (relgap <= 0.227)\n\n" + md(pd.DataFrame(rows, columns=["Dataset", "Frames", "Refused", "right (<=2s)", "between (2-8s)", "wrong (>8s)"])))

    # 2. medians
    cols = ["relgap", "rel14", "fine_margin", "crop_sig"]
    rows = []
    for n, f in D.items():
        z = f[f.refused]
        for oc in ("right", "wrong"):
            q = z[z.outcome == oc]
            rows.append([n, oc, len(q)] + [f"{q[c].median():.3f}" for c in cols])
    emit("\n### 2. Medians inside the zone\n\n" + md(pd.DataFrame(rows, columns=["Dataset", "outcome", "n"] + cols)))

    # 3. AUC
    feats = ["relgap", "rel14", "z1", "fine_margin", "neg_crop_sig", "s1", "f1"]
    rows = []
    for c in feats:
        r = [c]
        for n, f in D.items():
            z = f[f.refused]
            r.append(f"{auc(z[z.outcome == 'right'][c], z[z.outcome == 'wrong'][c]):.2f}")
        rows.append(r)
    emit("\n### 3. AUC inside the zone: P(a right frame has a higher value than a wrong frame); `neg_crop_sig` = minus crop spread in sigma\n\n"
         + md(pd.DataFrame(rows, columns=["Statistic"] + list(D))))

    # 4. rules fitted on Rajasthan, applied unchanged
    zf = D[FIT][D[FIT].refused].reset_index(drop=True)
    families = [("relgap > t", ["relgap"], "AND"), ("fine_margin > t", ["fine_margin"], "AND"), ("rel14 > t", ["rel14"], "AND"),
                ("crop_sig < t", ["neg_crop_sig"], "AND"), ("fine_margin > a OR rel14 > b", ["fine_margin", "rel14"], "OR"),
                ("relgap > a AND fine_margin > b AND crop_sig < c", ["relgap", "fine_margin", "neg_crop_sig"], "AND")]
    rows, specs = [], {}
    for name, cols_, mode in families:
        spec = fit_spec(zf, cols_, mode)
        specs[name] = (spec, mode)
        txt = f" {mode} ".join(f"{c.replace('neg_crop_sig', 'crop_sig')} {'<' if c == 'neg_crop_sig' else '>'} {abs(t):.3g}" for c, t in spec)
        loo = ""
        if not a.no_loo:
            lm = np.zeros(len(zf), bool)
            for i in range(len(zf)):
                tr = zf.drop(index=i).reset_index(drop=True)
                lm[i] = release(zf.iloc[[i]].reset_index(drop=True), fit_spec(tr, cols_, mode), mode)[0]
            loo = f"{zf.points_all.values[lm].sum() / (10 * len(D[FIT])):+.3f}"
        r = [name, txt]
        for n, f in D.items():
            z = f[f.refused].reset_index(drop=True)
            c = counts(f, release(z, spec, mode))
            r.append(f"{c['R']}/{c['zR']} right, {c['W']}/{c['zW']} wrong -> {c['gain']:+.3f}")
        rows.append(r + [loo])
    ceil = " | ".join(f"{counts(f, np.zeros(int(f.refused.sum()), bool))['ceil']:+.3f}" for f in D.values())
    emit("\n### 4. Rules fitted on Rajasthan (this pipeline) only, applied unchanged. Cell = right released / right in zone, wrong released / wrong in zone -> score gain\n"
         "\nCeiling (every right and in-between refused frame answered, every wrong one refused): " + ceil + "\n\n"
         + md(pd.DataFrame(rows, columns=["Rule", "Thresholds fitted on Rajasthan"] + list(D) + ["Rajasthan leave-one-out gain" if not a.no_loo else "-"])))

    # 5. plateau of the two transferable statistics
    for col, ts in (("fine_margin", [0.0, 0.05, 0.10, 0.12, 0.145, 0.17, 0.20, 0.25, 0.30]), ("rel14", [0.15, 0.19, 0.21, 0.23, 0.25, 0.28, 0.32])):
        rows = []
        for t in ts:
            r = [f"{t:.3f}"]
            for n, f in D.items():
                z = f[f.refused].reset_index(drop=True)
                c = counts(f, (z[col].values > t))
                r.append(f"{c['R']}/{c['B']}/{c['W']} -> {c['gain']:+.3f}")
            rows.append(r)
        emit(f"\n### 5. Threshold sweep, release if {col} > t (cell = right/between/wrong released -> gain; diagnostic, not used to fit)\n\n"
             + md(pd.DataFrame(rows, columns=["t"] + list(D))))
    if a.out:
        Path(a.out).write_text("\n".join(out) + "\n", encoding="utf-8")
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
