"""Record the 16 coarse candidates of a top-16 run: where the truth sits in the list, which one the pipeline chose.

    python scripts/top16_record.py --pred runs/rajasthan_290_500_2000_top16/pred.csv \
        --meta test_sets/rajasthan_290_frames_500_2000m.csv --out-dir runs/rajasthan_290_500_2000_top16/top16

Reads the `cands` column (every coarse candidate, coarse order: [lat, lon, coarse score, fine score, crop m]) and writes
  top16_candidates.csv  one row per frame x candidate: rank, scores, error to the truth in m and sigma, chosen or not
  top16_per_frame.csv   one row per frame: relgap, answer error, rank of the first candidate within 8 / 2 sigma of the
                        truth (inf = none of the 16), coarse rank of the chosen answer (nearest candidate to it)
  recall_topk.csv       % of frames with the truth within 8 / 2 sigma of one of the K best coarse candidates, K = 1..16,
                        per height band and overall
  top16_record.md       the same as tables
sigma = sqrt(8^2 + (3 max(alt,100)/fx)^2) m, as in scripts/evaluate.py.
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
from ppt.scoring import error_m, ps_sigma  # noqa: E402

KS_MD = [1, 2, 3, 4, 6, 8, 12, 16]


def parse(s):
    try:
        return np.asarray(json.loads(s), float).reshape(-1, 5)
    except (TypeError, ValueError):
        return np.zeros((0, 5))


def band_of(alt, edges):
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= alt < hi:
            return f"{lo:g}-{hi:g} m"
    return "other"


def first_rank(err_sigma, mult):
    hit = np.where(err_sigma <= mult)[0]
    return float(hit[0] + 1) if len(hit) else np.inf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--edges", default="500,800,1200,1600,2000")
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    edges = [float(x) for x in a.edges.split(",")]
    p, m = pd.read_csv(a.pred), pd.read_csv(a.meta)
    d = m[["filename", "lat_gtruth", "lon_gtruth", "alt", "cam_fx"]].merge(p, on="filename", suffixes=("", "_p"))
    if len(d) < len(p):
        print(f"WARNING: {len(p) - len(d)} predicted frames are not in the meta file")

    long_rows, frame_rows = [], []
    for r in d.itertuples(index=False):
        c = parse(r.cands)
        sig = float(ps_sigma(np.array([r.alt]), np.array([r.cam_fx]))[0])
        n = len(c)
        e = error_m(c[:, 0], c[:, 1], np.full(n, r.lat_gtruth), np.full(n, r.lon_gtruth)) if n else np.zeros(0)
        es = e / sig
        ans_e = float(error_m(np.array([r.lat_answer]), np.array([r.lon_answer]),
                              np.array([r.lat_gtruth]), np.array([r.lon_gtruth]))[0]) if pd.notna(r.lat_answer) else np.nan
        if n and pd.notna(r.lat_answer):
            dc = error_m(c[:, 0], c[:, 1], np.full(n, r.lat_answer), np.full(n, r.lon_answer))
            chosen, chosen_d = int(np.argmin(dc)) + 1, float(dc.min())
        else:
            chosen, chosen_d = 0, np.nan
        for k in range(n):
            long_rows.append(dict(filename=r.filename, alt=r.alt, sigma_m=sig, rank=k + 1, lat=c[k, 0], lon=c[k, 1],
                                  coarse=c[k, 2], fine=c[k, 3], crop_m=c[k, 4], err_m=e[k], err_sigma=es[k],
                                  within_2s=bool(es[k] <= 2), within_8s=bool(es[k] <= 8), chosen=(k + 1 == chosen)))
        frame_rows.append(dict(filename=r.filename, alt=r.alt, band=band_of(r.alt, edges), status=r.status,
                               relgap=r.reject_stat, refused=r.refused, n_cands=n, sigma_m=sig, answer_err_m=ans_e,
                               answer_err_sigma=ans_e / sig, truth_rank_8s=first_rank(es, 8),
                               truth_rank_2s=first_rank(es, 2), chosen_rank=chosen, chosen_dist_m=chosen_d,
                               decided_by=r.decided_by))
    L, F = pd.DataFrame(long_rows), pd.DataFrame(frame_rows)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    L.to_csv(out / "top16_candidates.csv", index=False)
    F.to_csv(out / "top16_per_frame.csv", index=False)

    groups = [(b, F[F.band == b]) for b in sorted(F.band.unique(), key=lambda s: float(s.split("-")[0]) if s[0].isdigit() else 1e9)]
    groups.append(("All", F))
    rec = []
    for mult in (8, 2):
        col = f"truth_rank_{mult}s"
        for name, g in groups:
            for K in range(1, 17):
                rec.append(dict(within=f"{mult} sigma", band=name, frames=len(g), K=K, hits=int((g[col] <= K).sum()),
                                pct=100 * (g[col] <= K).mean()))
    R = pd.DataFrame(rec)
    R.to_csv(out / "recall_topk.csv", index=False)

    title = a.name or f"{len(F)} frames"
    md = [f"# Top-16 coarse candidates: {title}", "",
          f"Run: `{a.pred}`; meta: `{a.meta}`. {len(F)} frames, {int(F.n_cands.eq(16).sum())} with 16 candidates logged.", ""]
    for mult in (8, 2):
        md += [f"## Truth within {mult}σ of one of the K best coarse candidates (% of frames)", "",
               "| Height (frames) | " + " | ".join(f"K={k}" for k in KS_MD) + " |",
               "|---|" + "---|" * len(KS_MD)]
        for name, g in groups:
            sub = R[(R.within == f"{mult} sigma") & (R.band == name)].set_index("K")
            md.append(f"| {name} ({len(g)}) | " + " | ".join(f"{sub.pct[k]:.1f}" for k in KS_MD) + " |")
        md.append("")
    md += ["## Rank of the chosen answer in the coarse list (nearest candidate to the would-be answer)", "",
           "| Coarse rank | Frames | Answer ≤ 2σ | Answer > 8σ (wrong) |", "|---|---|---|---|"]
    rk = F.chosen_rank.clip(upper=5).map(lambda x: "5–16" if x == 5 else str(int(x)))
    for v in ["1", "2", "3", "4", "5–16"]:
        g = F[rk == v]
        md.append(f"| {v} | {len(g)} | {int((g.answer_err_sigma <= 2).sum())} | {int((g.answer_err_sigma > 8).sum())} |")
    far = F[(F.truth_rank_8s > 4) & np.isfinite(F.truth_rank_8s)]
    miss = F[~np.isfinite(F.truth_rank_8s)]
    md += ["", f"Truth (≤ 8σ) only at rank 5–16: **{len(far)}** frames; not among the 16 at all: **{len(miss)}** frames.",
           f"Wrong answers (> 8σ): {int((F.answer_err_sigma > 8).sum())}, of which the truth was in the 16 on "
           f"{int(((F.answer_err_sigma > 8) & np.isfinite(F.truth_rank_8s)).sum())}.", ""]
    (out / "top16_record.md").write_text("\n".join(md), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")     # Windows console default (cp1252) has no sigma
    print("\n".join(md))


if __name__ == "__main__":
    main()
