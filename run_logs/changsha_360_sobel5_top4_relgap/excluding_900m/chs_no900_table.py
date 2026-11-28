"""Changsha 360 run with the 34 frames of train_changsha_city5_300_ortho_night removed (326 frames); same logs, no re-run."""
OUTDIR = '/home/aero/ideaforge_sobel5_top4_youdenStat/ideaforge_sobel5_top4_youdenStat/run_logs/changsha_360_sobel5_top4_relgap/excluding_900m'
import sys, numpy as np, pandas as pd
sys.path.insert(0, "/home/aero/ideaforge_sobel5_top4_youdenStat/ideaforge_sobel5_top4_youdenStat/code/scripts"); sys.path.insert(0, "/home/aero/ideaforge_sobel5_top4_youdenStat/ideaforge_sobel5_top4_youdenStat/code")
from evaluate import load, youden
f = load("/home/aero/ideaforge_sobel5_top4_youdenStat/ideaforge_sobel5_top4_youdenStat/run_logs/changsha_360_sobel5_top4_relgap/pred.csv", "/home/aero/ideaforge_sobel5_top4_youdenStat/ideaforge_sobel5_top4_youdenStat/data/test_sets/changsha_360_disc5km.csv", "relgap", 0.227)
m = pd.read_csv("/home/aero/ideaforge_sobel5_top4_youdenStat/ideaforge_sobel5_top4_youdenStat/data/test_sets/changsha_360_disc5km.csv")[["filename", "sequence", "place", "condition"]]; f = f.merge(m, on="filename")
TAG, DROP_NIGHT = sys.argv[1], sys.argv[2] == "night"
EXC = "train_changsha_city5_300_ortho_night"; n_all = len(f)
f = f[f.alt != 900]
if DROP_NIGHT: f = f[f.sequence != EXC]
f = f.reset_index(drop=True)
def table(thr):
    rows = []
    for a in [700, 1200, 1500, 1700, 2000, None]:
        g = f if a is None else f[f.alt == a]; n = len(g); e = g.err_sigma.values
        ref = (g.stat.values <= thr) if thr is not None else np.zeros(n, bool); ans = ~ref; pc = lambda k: 100 * (k & ans).sum() / n
        rows.append({"Height (frames)": f"{'ALL' if a is None else str(a)+' m'} ({n})", "<=1s": pc(e <= 1), "1-2s": pc((e > 1) & (e <= 2)), "2-4s": pc((e > 2) & (e <= 4)), "4-8s": pc((e > 4) & (e <= 8)),
                     ">8s wrong": pc(e > 8), "refused %": 100 * ref.mean(), "refused n": int(ref.sum()), "within 2s": pc(e <= 2),
                     "median err m": float(np.nanmedian(g.err_m.values[ans])) if ans.any() else np.nan, "score": np.where(ref, 0, g.points_all.values).sum() / (10 * n), "wrong answered": int(((e > 8) & ans).sum())})
    return pd.DataFrame(rows)
def md(t):
    c = list(t.columns); s = "| " + " | ".join(c) + " |\n|" + "---|" * len(c) + "\n"
    for _, r in t.iterrows(): s += "| " + " | ".join(str(r[k]) if k == c[0] else (f"{r[k]:.3f}" if k == "score" else (str(int(r[k])) if k in ("refused n", "wrong answered") else f"{r[k]:.1f}")) for k in c) + " |\n"
    return s
x = f.stat.values; pts = f.points_all.values; r, w = (f.err_sigma <= 2).values, (f.err_sigma > 8).values; mid = ~r & ~w; r1, r2 = x <= .197, x <= .227
title = "900 m band removed" + (" and the city5 night sequence removed" if DROP_NIGHT else "")
rem = "all 60 frames at 900 m" + (" and the 34 frames of " + EXC + " (1700 m)" if DROP_NIGHT else "")
out = "# Changsha, " + title + ": " + str(len(f)) + " of " + str(n_all) + " frames (sobel5, top 4, no DEM)\n\nRemoved: " + rem + ". Same run as run_logs/changsha_360_sobel5_top4_relgap; thresholds applied offline.\n\n"
out += "## relgap <= 0.197\n\n" + md(table(0.197)) + "\n## relgap <= 0.227\n\n" + md(table(0.227)) + "\n## Answer every frame\n\n" + md(table(None))
out += "\n## Refusal table (2x2)\n\n| | 0.197: Refused | 0.197: Answered | 0.227: Refused | 0.227: Answered | Total |\n|---|---|---|---|---|---|\n"
out += f"| Right (<= 2 sigma) | {(r&r1).sum()} | {(r&~r1).sum()} | {(r&r2).sum()} | {(r&~r2).sum()} | {r.sum()} |\n| Wrong (> 8 sigma) | {(w&r1).sum()} | {(w&~r1).sum()} | {(w&r2).sum()} | {(w&~r2).sum()} | {w.sum()} |\n| In between | {(mid&r1).sum()} | {(mid&~r1).sum()} | {(mid&r2).sum()} | {(mid&~r2).sum()} | {mid.sum()} |\n| Total | {r1.sum()} | {(~r1).sum()} | {r2.sum()} | {(~r2).sum()} | {len(f)} |\n"
out += f"\nWrong frames caught: 0.197 {(w&r1).sum()}/{w.sum()} = {100*(w&r1).sum()/w.sum():.1f}%, 0.227 {(w&r2).sum()}/{w.sum()} = {100*(w&r2).sum()/w.sum():.1f}%. Right frames refused: 0.197 {(r&r1).sum()}/{r.sum()} = {100*(r&r1).sum()/r.sum():.1f}%, 0.227 {(r&r2).sum()}/{r.sum()} = {100*(r&r2).sum()/r.sum():.1f}%.\n"
out += "\n## Frames per outcome: answer all -> 0.227 -> 0.197\n\n| Outcome | Points | answer all | 0.227 | 0.197 |\n|---|---|---|---|---|\n"
e = f.err_sigma.values
for lab, pt, mk in [("<= 1 sigma", "+10", e <= 1), ("1-2 sigma", "+6", (e > 1) & (e <= 2)), ("2-4 sigma", "+3", (e > 2) & (e <= 4)), ("4-8 sigma", "0", (e > 4) & (e <= 8)), ("> 8 sigma wrong", "-20", e > 8)]:
    out += f"| {lab} | {pt} | {mk.sum()} | {(mk&~r2).sum()} | {(mk&~r1).sum()} |\n"
out += f"| Refused | 0 | 0 | {r2.sum()} | {r1.sum()} |\n| **Points** | | {int(pts.sum())} | {int(np.where(r2,0,pts).sum())} | {int(np.where(r1,0,pts).sum())} |\n"
TH = [0, .05, .10, .15, .197, .227, .25, .30, .35, .40, .50]
out += "\n## Threshold sweep (score)\n\n| t | " + " | ".join(str(t) for t in TH) + " |\n|" + "---|" * 12 + "\n| Changsha subset | " + " | ".join(f"{np.where(x<=t,0,pts).sum()/(10*len(f)):.3f}" for t in TH) + " |\n"
best = np.where(w, 0, pts).sum() / (10 * len(f)); ans = np.where(r1, 0, pts).sum() / (10 * len(f))
from evaluate import auc
out += f"\nAUC right vs wrong {auc(x, r, w):.3f}; best possible from the current answers {best:.3f}; at 0.197 {ans:.3f}; gap {best-ans:.3f} = wrong answered {int(((~r1)&w).sum())} frames ({20*((~r1)&w).sum()/(10*len(f)):.3f}) + right/in-between refused {int((r1&~w).sum())} frames; relgap medians wrong {np.median(x[w]):.3f}, right {np.median(x[r]):.3f}; wrong frames with relgap > 0.30: {int((w&(x>.3)).sum())} of {w.sum()}.\n"
rng = np.random.default_rng(0); B = 1000; THR = 0.227
def cut(xx, rt, wr):
    j, t, _, _ = youden(xx, rt, wr); u = np.unique(xx[np.isfinite(xx)]); nx = u[u > t]; return ((t + nx[0]) / 2 if len(nx) else t), j
def sc(g, th): return np.where(g.stat.values <= th, 0, g.points_all.values).sum() / (10 * len(g))
groups = [g.index.values for _, g in f.groupby("sequence")]; t0, j0 = cut(x, r, w)
out += f"\n## Bootstrap of Youden's threshold, 1000 resamples\n\nFull-sample Youden t = {t0:.4f} (J = {j0:.3f}); score at {THR} = {sc(f, THR):.3f}, at t = {sc(f, t0):.3f}; {len(groups)} sequences.\n\n| Resampling | valid | median | 95% interval | contains 0.227 | share t* >= 0.227 | OOB score at own t* | OOB score at 0.227 |\n|---|---|---|---|---|---|---|---|\n"
for byseq, lab in ((False, "frames"), (True, "sequences")):
    rows = []
    for b in range(B):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) if byseq else rng.integers(0, len(f), len(f)); g = f.loc[idx].reset_index(drop=True)
        rt, wr = (g.err_sigma <= 2).values, (g.err_sigma > 8).values
        if rt.sum() == 0 or wr.sum() < 2: continue
        t, _ = cut(g.stat.values, rt, wr); oob = f.loc[np.setdiff1d(np.arange(len(f)), np.unique(idx))]
        rows.append((t, sc(oob, t) if len(oob) else np.nan, sc(oob, THR) if len(oob) else np.nan))
    Rr = np.array(rows); lo, med, hi = np.percentile(Rr[:, 0], [2.5, 50, 97.5])
    out += f"| {lab} | {len(Rr)} | {med:.3f} | [{lo:.3f}, {hi:.3f}] | {'yes' if lo <= THR <= hi else '**no**'} | {np.mean(Rr[:,0] >= THR):.1%} | {np.nanmean(Rr[:,1]):.3f} | {np.nanmean(Rr[:,2]):.3f} |\n"
open(OUTDIR + "/CHANGSHA_" + TAG + "_TABLES.md", "w").write(out); print(out)
