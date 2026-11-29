"""Equivalence check of two pred.csv files (same frames): answer distance in metres, status / refusal agreement, score and
statistic differences. usage: equiv_check.py REF.csv NEW.csv [--tol-m 0.5]"""
import argparse, sys
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("ref"); ap.add_argument("new"); ap.add_argument("--tol-m", type=float, default=0.5)
ap.add_argument("--quiet", action="store_true")
a = ap.parse_args()
r, n = pd.read_csv(a.ref), pd.read_csv(a.new)
m = r.merge(n, on="filename", suffixes=("_r", "_n"))
lat0 = np.deg2rad(m.lat_answer_r.fillna(0).values)
dn = (m.lat_answer_n - m.lat_answer_r) * 111_320.0
de = (m.lon_answer_n - m.lon_answer_r) * 111_320.0 * np.cos(lat0)
d = np.hypot(dn, de)
out = pd.DataFrame(dict(file=m.filename.str[:6], alt=m.alt.round() if "alt" in m else np.nan, dist_m=d.round(3),
                        status_r=m.status_r, status_n=m.status_n,
                        score_d=(m.score_n - m.score_r).round(5), stat_r=m.reject_stat_r.round(3), stat_n=m.reject_stat_n.round(3)))
if not a.quiet:
    print(out.to_string(index=False))
same_status = int((m.status_r == m.status_n).sum())
print(f"frames {len(m)} | same status {same_status}/{len(m)} | answer moved: max {np.nanmax(d):.3f} m, median {np.nanmedian(d):.3f} m, "
      f"> {a.tol_m} m on {int((d > a.tol_m).sum())} | max |score diff| {np.nanmax(np.abs(m.score_n - m.score_r)):.5f} | "
      f"max |stat diff| {np.nanmax(np.abs(m.reject_stat_n - m.reject_stat_r)):.4f}")
