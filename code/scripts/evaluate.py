"""Score a run: competition points with and without the refusal rule, the height x sigma table, and the Youden point.

    python scripts/evaluate.py --pred pred.csv --meta meta.csv                      # tile rule (needs tile_cons logged)
    python scripts/evaluate.py --pred pred.csv --meta meta.csv --reject absgap      # re-apply another rule offline
    python scripts/evaluate.py --pred pred.csv --meta meta.csv --reject relgap --reject-thr 0.195 --out-dir eval_out

Works on this pipeline's output and on the older logs in runs/ (any pred CSV with a `cands` column made with
--area-log-cands: the rule is re-computed from the logged coarse scores, so a run never has to be repeated to try another
rule or threshold). The tile rule (default) is measured after the precise check, so it is read from the logged
`tile_cons` column (runs made with --reject tile); its threshold can still be changed offline. The meta CSV needs
lat_gtruth, lon_gtruth, alt, cam_fx.

Definitions (problem statement): sigma = sqrt(8^2 + (3 GSD)^2), GSD = max(alt, 100) / cam_fx; error <= 1/2/4/8 sigma ->
+10/+6/+3/0 points, > 8 sigma -> -20 ("wrong"), refused / no answer -> 0; score = points / (10 x frames).
"Right" = error <= 2 sigma. Youden's J of the refusal statistic: max over thresholds t of (share of wrong frames refused)
- (share of right frames refused), refusing when statistic <= t; on Rajasthan 182 (base) it is 0.227.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppt.scoring import error_m, ps_points, ps_sigma  # noqa: E402
from ppt.search import reject  # noqa: E402

BANDS = [(0, 400), (400, 800), (800, 1200), (1200, 1600), (1600, 2000), (2000, 1e9)]


def coarse_scores(cands: str):
    try:
        c = np.asarray(json.loads(cands), float).reshape(-1, 5)
    except (TypeError, ValueError):
        return np.array([])
    return c[:, 2]


def load(pred_csv, meta_csv, rule, thr):
    p = pd.read_csv(pred_csv)
    m = pd.read_csv(meta_csv)
    d = m[["filename", "lat_gtruth", "lon_gtruth", "alt", "cam_fx"]].merge(p, on="filename", suffixes=("_m", ""))
    if len(d) < len(p):
        print(f"WARNING: {len(p) - len(d)} predicted frames are not in the meta file")
    alt = d["alt_m"] if "alt_m" in d else d["alt"]
    la = d["lat_answer"] if "lat_answer" in d else d["lat"]      # the would-be answer (answer-all)
    lo = d["lon_answer"] if "lon_answer" in d else d["lon"]
    sig = ps_sigma(alt.values, d.cam_fx.values)
    err = error_m(la.values, lo.values, d.lat_gtruth.values, d.lon_gtruth.values)
    out = pd.DataFrame(dict(filename=d.filename, alt=alt.values, err_m=err, sigma=sig, err_sigma=err / sig,
                            points_all=ps_points(err, sig)))
    if rule == "tile":
        if "tile_cons" not in d:
            raise SystemExit("no `tile_cons` column in the predictions: the tile rule can only be read from a run made "
                             "with --reject tile (use --reject relgap / absgap / off for older logs)")
        out["stat"] = d.tile_cons.values
        out["refused"] = [reject.refuse(v, rule, thr) for v in out.stat]
    elif "cands" in d:
        S = [coarse_scores(c) for c in d.cands]
        out["s1"] = [s[0] if len(s) > 0 else np.nan for s in S]
        out["s2"] = [s[1] if len(s) > 1 else np.nan for s in S]
        out["stat"] = [reject.coarse_stat(s, rule) for s in S]
        out["refused"] = [reject.refuse(v, rule, thr) for v in out.stat]
    else:
        if rule != "off":
            print("WARNING: no `cands` column -> the refusal rule cannot be applied (rule off)")
        out["stat"], out["refused"] = np.nan, False
    out["points"] = np.where(out.refused, 0.0, out.points_all)
    return out


def youden(stat, right, wrong):
    """Threshold t maximising (wrong refused share) - (right refused share), refusing stat <= t."""
    x = np.asarray(stat, float)
    keep = (right | wrong) & np.isfinite(x)
    x, w = x[keep], wrong[keep]
    if w.sum() == 0 or (~w).sum() == 0:
        return np.nan, np.nan, np.nan, np.nan
    best = (-np.inf, np.nan, np.nan, np.nan)
    for t in np.unique(x):
        tpr = ((x <= t) & w).sum() / w.sum()
        fpr = ((x <= t) & ~w).sum() / (~w).sum()
        if tpr - fpr > best[0]:
            best = (tpr - fpr, float(t), tpr, fpr)
    return best


def auc(stat, right, wrong):
    """Chance that a random right frame has a higher statistic than a random wrong one (ties 0.5)."""
    x = np.asarray(stat, float)
    keep = (right | wrong) & np.isfinite(x)
    x, y = x[keep], right[keep]
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    r = pd.Series(x).rank().values
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def sigma_table(f):
    rows = []
    for lo, hi in BANDS + [(None, None)]:
        g = f if lo is None else f[(f.alt >= lo) & (f.alt < hi)]
        if not len(g):
            continue
        e = g.err_sigma
        rows.append(dict(band="ALL" if lo is None else (f"{lo}-{hi:.0f} m" if hi < 1e8 else f">= {lo} m"), frames=len(g),
                         le1=100 * (e <= 1).mean(), le2=100 * (e <= 2).mean(), le4=100 * (e <= 4).mean(),
                         le8=100 * (e <= 8).mean(), gt8_wrong=100 * (e > 8).mean(),
                         score_all=g.points_all.sum() / (10 * len(g)), refused=int(g.refused.sum()),
                         score_rule=g.points.sum() / (10 * len(g))))
    return pd.DataFrame(rows).round(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pred", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--reject", default=reject.DEFAULT_RULE, choices=reject.RULES)
    ap.add_argument("--reject-thr", type=float, default=None)
    ap.add_argument("--out-dir", default="", help="also write per_frame.csv, sigma_table.csv, summary.csv here")
    a = ap.parse_args()
    f = load(a.pred, a.meta, a.reject, a.reject_thr)
    n = len(f)
    right, wrong = (f.err_sigma <= 2).values, (f.err_sigma > 8).values
    ref = f.refused.values
    thr = reject.threshold(a.reject, a.reject_thr)
    S = dict(frames=n, rule=a.reject, threshold=thr, wrong=int(wrong.sum()), right=int(right.sum()),
             score_answer_all=f.points_all.sum() / (10 * n), score_with_rule=f.points.sum() / (10 * n),
             score_best_possible=np.where(wrong, 0.0, f.points_all).sum() / (10 * n),
             refused=int(ref.sum()), refused_wrong=int((ref & wrong).sum()), refused_right=int((ref & right).sum()),
             refused_between=int((ref & ~right & ~wrong).sum()), wrong_answered=int((~ref & wrong).sum()),
             right_share_of_answered_before=100 * right.sum() / n,
             right_share_of_answered_after=100 * (right & ~ref).sum() / max((~ref).sum(), 1))
    if a.reject != "off" and ("s1" in f or a.reject == "tile"):
        S["auc"] = auc(f.stat.values, right, wrong)
        j, t, tpr, fpr = youden(f.stat.values, right, wrong)
        S.update(youden_J=j, youden_threshold=t, youden_wrong_refused=tpr, youden_right_refused=fpr,
                 score_at_youden=np.where(f.stat.values <= t, 0.0, f.points_all).sum() / (10 * n) if np.isfinite(t) else np.nan)
    print(f"{a.pred}: {n} frames, rule {a.reject}" + (f" <= {thr:g}" if a.reject != "off" else ""))
    print(f"  answer every frame : score {S['score_answer_all']:.3f}, wrong (> 8 sigma) {S['wrong']}, right (<= 2 sigma) "
          f"{S['right']}")
    print(f"  with the rule      : score {S['score_with_rule']:.3f}, refused {S['refused']} ({S['refused_wrong']} wrong, "
          f"{S['refused_right']} right, {S['refused_between']} between), wrong still answered {S['wrong_answered']}")
    print(f"  right share of answered frames {S['right_share_of_answered_before']:.1f}% -> "
          f"{S['right_share_of_answered_after']:.1f}%   best possible (refuse exactly the wrong) {S['score_best_possible']:.3f}")
    if "auc" in S:
        print(f"  statistic: AUC right vs wrong {S['auc']:.3f}; Youden's J {S['youden_J']:.3f} at threshold "
              f"{S['youden_threshold']:.4f} (refuses {100 * S['youden_wrong_refused']:.0f}% of wrong, "
              f"{100 * S['youden_right_refused']:.0f}% of right; score {S['score_at_youden']:.3f}, in-sample)")
    tab = sigma_table(f)
    print("\nHEIGHT x ERROR IN SIGMA (% of frames, cumulative; score_all = answer every frame, score_rule = with the rule)")
    print(tab.to_string(index=False))
    if a.out_dir:
        o = Path(a.out_dir)
        o.mkdir(parents=True, exist_ok=True)
        f.to_csv(o / "per_frame.csv", index=False)
        tab.to_csv(o / "sigma_table.csv", index=False)
        pd.DataFrame([S]).to_csv(o / "summary.csv", index=False)
        print(f"\nwrote {o}/per_frame.csv, sigma_table.csv, summary.csv")


if __name__ == "__main__":
    main()
