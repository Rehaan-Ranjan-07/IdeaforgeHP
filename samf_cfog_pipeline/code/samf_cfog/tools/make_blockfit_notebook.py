"""Writes blockfit_colab.ipynb (next to the samf_cfog folder): reruns the current pipeline (variant blocks_wide_fit = blocks_wide + per-block logging, answers unchanged) on Pokaran and
Dahisar and tests, offline and against the truth, whether the blocks' own shifts (median / plane fit / similarity fit read at the drone pixel) would give a better position than the
whole-frame answer. Built from final_pipeline_check_colab.ipynb (run tools/make_derived_notebook.py first), which supplies the Drive / setup / helper cells."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "final_pipeline_check_colab.ipynb"
NB = ROOT.parent / "blockfit_colab.ipynb"
NL = chr(10)
cells = json.load(open(BASE, encoding="utf-8"))["cells"]


def src(c):
    return "".join(c["source"])


def setsrc(c, text):
    c["source"] = text.strip(NL).splitlines(True)


def md(s):
    return dict(cell_type="markdown", metadata={}, source=s.strip(NL).splitlines(True))


def code(s):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip(NL).splitlines(True))


def rep(text, a, b):
    assert a in text, a[:70]
    return text.replace(a, b, 1)


# ---- locate the cells of the base notebook by content (not by index)
def find(substr, kind=None, start=0):
    for i in range(start, len(cells)):
        if substr in src(cells[i]) and (kind is None or cells[i]["cell_type"] == kind):
            return i
    raise KeyError(substr)


i_intro = 0
i_set = find('VARIANT_LIST = "blocks_wide"', "code")
i_help = find("def site_cfg(D, name, index_d1):", "code")
i_smoke_p = find('smoke(DP, "pokaran")', "code")
i_smoke_d = find('smoke(DD, "dahisar")', "code")
i_tab_p = find('root_pok = tables(DP, "pokaran")', "code")
i_tab_d = find('root_dah = tables(DD, "dahisar")', "code")
i_sum = find("S.to_csv(", "code")
i_read = find("## How to read it", "markdown")

# ---- intro
cells[i_intro] = md("""
# Do the blocks' own shifts give a better position? Offline test on Pokaran and Dahisar (the current pipeline, answers unchanged)

**Why.** On Pokaran the loss is mostly precision, not refusals: 45 answered frames with a tilt above 10 degrees (almost all banked: median roll 14 degrees) earn 4.1 points per frame against 9.2 for the others (about 228 points, 0.128 ps),
and the error follows the tilt. Dahisar is fine at the same tilt (mostly pitch). The evidence test already matches 25 blocks of the frame on their own. Each used block gives **the shift of the whole frame that this block alone implies**
(its best placement minus its corner) at the block's centre `p_i` (relative to the drone pixel). If the flattened frame is slightly wrong (tilt, height, yaw) these shifts change smoothly across the frame, and a low-order model
fitted to the AGREEING blocks gives the shift `t` at the drone pixel (p = 0), which is the position we answer. **No truth is used to compute it; the truth only grades it, offline.**

**What this notebook does.** It reruns the variant `blocks_wide_fit` = `blocks_wide` (the current pipeline) + the per-block shifts and four position estimates logged for the best place of every frame (`blocks_best.fit` in `candidates.jsonl`).
**The answers must not change** (the notebook checks them against the earlier `blocks_wide` run; frames stopped by the time budget can differ a little with the GPU speed). Then `pipeline/block_fit_eval.py` compares, against the truth:

| estimator | what it is |
|---|---|
| `whole` | the answer as it is |
| `median` | per-component median of the agreeing blocks' shifts |
| **`affine`** | least squares `s(p) = t + A p` over the agreeing blocks (6 unknowns, 2 equations per block, needs >= 4 agreeing blocks); **used only where its own standard error at the drone pixel is below the scoring tolerance (`ok`)**, else the whole-frame answer |
| `sim` | least squares `s(p) = t + k p + theta J p` (a scale and a turn about the drone pixel; needs >= 3 blocks), guarded the same way |
| `affine_all`, `sim_all` | the fits without the guard |

Tables: all answered frames, by height band, **by tilt (0-3, 3-6, 6-10, > 10 degrees)**, how often each fit exists, paired better / worse than `whole`.

**Decision rule, written before the run.** The primary candidate is the **guarded plane fit (`affine`)**. It is adopted only if, on BOTH Pokaran and Dahisar, it raises the points of the answered frames over the whole-frame answer and adds no wrong (-20) answer,
and on Pokaran's frames with tilt above 10 degrees the gain is positive. It must then be confirmed on Changsha (nadir): it must not lower the points there. If anything fails, the whole-frame answer stays. The other estimators are shown for information;
adopting one of them would need the same test on a fresh site. Reading the size: one frame is at most 10 points; a few frames' worth is within noise.
The model class (a plane) is a **choice** (the first-order shape of a smooth distortion); least squares is unweighted; "at least 4 blocks" is a count (6 unknowns, 2 equations per block, so 3 blocks fit exactly), not a tuned number.
**Limit to keep in mind:** a tilt error moves the nadir point with little distortion of the frame (about 1 m per degree at the frame edge), so the fit may not see it; the test says whether it does.

**Time (T4):** Pokaran about 15 min set-up + 25 min run; Dahisar about 10 min + 45 min; the fit logging adds little. Resumable.
**Needs on Drive (`newdataet1`):** the new `samf_cfog_code.zip` (it has `pipeline/block_fit.py`, `block_fit_eval.py` and the variant `blocks_wide_fit`; restart the Colab session after replacing it); everything the final-pipeline check needs (checkpoints, indexes, maps, baselines, the earlier `results/final_pipeline_check/<site>/run/blocks_wide`).
""")

# ---- settings: the variant and a separate results folder
s = src(cells[i_set])
s = rep(s, 'VARIANT_LIST = "blocks_wide"', 'VARIANT_LIST = "blocks_wide_fit"')
s = rep(s, 'RESULTS = f"{DRIVE}/results/final_pipeline_check"', 'RESULTS = f"{DRIVE}/results/final_pipeline_check_blockfit"')
setsrc(cells[i_set], s)

# ---- helpers: the identity check, the logged-fit check, the evaluation
s = src(cells[i_help])
s = s.rstrip() + NL + NL + '''def check_fit_logged(name):
    # the smoke run must have logged the per-block shifts and the estimates for the best place
    import json as _j
    L = [ _j.loads(l) for l in open(f"{RESULTS}/{name}/smoke/{VARIANT_LIST}/candidates.jsonl") ]
    for c in L[:6]:
        f = (c.get("blocks_best") or {}).get("fit")
        print(c["filename"][-14:], "| blocks used / agreeing:", (f or {}).get("n_use"), "/", (f or {}).get("n_agree"),
              "| affine:", ("se %.2f px, ok %s" % (f["affine"]["se_px"], f["affine"]["ok"])) if f and f.get("affine") else None,
              "| sim:", ("se %.2f px" % f["sim"]["se_px"]) if f and f.get("sim") else None)
    assert any((c.get("blocks_best") or {}).get("fit") for c in L), "no fit logged: the code zip on Drive is old"

def fit_eval(D, name):
    run = f"{RESULTS}/{name}/run/{VARIANT_LIST}"
    old = f"{DRIVE}/results/final_pipeline_check/{name}/run/blocks_wide/predictions.csv"
    if os.path.exists(old):
        a = pd.read_csv(f"{run}/predictions.csv").drop_duplicates("filename", keep="last")
        b = pd.read_csv(old).drop_duplicates("filename", keep="last")
        m = a.merge(b, on="filename", suffixes=("", "_old"))
        same = (m.status == m.status_old) & ((m.lat.fillna(0) - m.lat_old.fillna(0)).abs() < 1e-7) & ((m.lon.fillna(0) - m.lon_old.fillna(0)).abs() < 1e-7)
        print(f"[{name}] the logging must not change an answer: {int(same.sum())} of {len(m)} frames identical to the earlier blocks_wide run "
              f"(frames stopped by the time budget may differ with the GPU speed: {int(a.stop.fillna('').str.startswith('time').sum())} here)")
    else:
        print(f"[{name}] no earlier blocks_wide run to compare the answers with ({old})")
    sh(f"python -m pipeline.block_fit_eval --run {run} --meta {D['meta']} --name {name} --out {RESULTS}/{name}/fit")
'''
setsrc(cells[i_help], s)

# ---- smoke cells: also show the logged fit
for i, nm in ((i_smoke_p, "pokaran"), (i_smoke_d, "dahisar")):
    s = src(cells[i]).rstrip() + NL + f'    check_fit_logged("{nm}")'
    setsrc(cells[i], s)

# ---- the offline test after each site's tables; build the new list of cells
new = []
for i, c in enumerate(cells):
    if i == i_intro:
        new.append(cells[i])
        continue
    if i == i_read:
        continue                                                              # replaced below
    new.append(c)
    if i == i_tab_p:
        new += [md("### The block-fit test, Pokaran (offline, truth only used to grade)"), code('if "pokaran" in SITES:' + NL + '    fit_eval(DP, "pokaran")')]
    if i == i_tab_d:
        new += [md("### The block-fit test, Dahisar"), code('if "dahisar" in SITES:' + NL + '    fit_eval(DD, "dahisar")')]
    if i == i_sum:
        new += [md("## The decision rule applied (copy this back)"), code('''
rows = []
for s in SITES:
    t = pd.read_csv(f"{RESULTS}/{s}/fit/fit_eval_{s}.csv")
    rows.append(t)
F = pd.concat(rows)
F.to_csv(f"{RESULTS}/fit_eval_all.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 40)
print("all answered frames, points against the whole-frame answer:")
print(F[F.group == "all"][["site", "estimator", "frames", "used", "points", "vs_whole", "within1", "wrong", "median_err_m", "better", "worse"]].to_string(index=False))
print()
print("by tilt:")
print(F[F.group.str.startswith("tilt_bin") & F.estimator.isin(["whole", "affine"])][["site", "group", "estimator", "frames", "used", "points", "vs_whole", "within1", "median_err_m", "better", "worse"]].to_string(index=False))
print()
ok_all = True
for s in SITES:
    w = F[(F.site == s) & (F.group == "all") & (F.estimator == "whole")].iloc[0]
    a = F[(F.site == s) & (F.group == "all") & (F.estimator == "affine")].iloc[0]
    good = (a.points > w.points) and (a.wrong <= w.wrong)
    ok_all &= bool(good)
    print(f"{s}: affine (guarded) {int(a.points) - int(w.points):+d} points, wrong {int(a.wrong)} vs {int(w.wrong)} -> {'passes' if good else 'fails'}")
if "pokaran" in SITES:
    h = F[(F.site == "pokaran") & (F.group == "tilt_bin >10")]
    if len(h):
        w, a = h[h.estimator == "whole"].iloc[0], h[h.estimator == "affine"].iloc[0]
        print(f"pokaran, tilt > 10 deg: affine {int(a.points) - int(w.points):+d} points ({int(w.frames)} frames) -> {'passes' if a.points > w.points else 'fails'}")
        ok_all &= bool(a.points > w.points)
print("RULE:", "all conditions pass on the development sites: confirm on Changsha next" if ok_all else "not adopted: the whole-frame answer stays")
''')]
new.append(md("""
## How to read it (the rule is in the first cell, decided before the run)
- First look at the identity line of each site: the answers of this run must equal the earlier `blocks_wide` run (the logging changes nothing). Small differences can only come from frames stopped by the time budget.
- `affine` (guarded) is the candidate; `used` says on how many frames the guard allowed it. A correction that is mostly small and does not hurt is also a result.
- Look at the tilt table: the idea can only matter where the tilt is large. If `affine` gains on tilt > 10 degrees on Pokaran and does not lose elsewhere, it passes the first two conditions.
- Send back: `fit_eval_all.csv` (in `newdataet1/results/final_pipeline_check_blockfit/`), the printed rule lines, and the two identity lines. The per-frame files `fit_eval_frames_<site>.csv` are in each site's `fit` folder.
"""))
nb = dict(cells=new, metadata=json.load(open(BASE, encoding="utf-8"))["metadata"], nbformat=4, nbformat_minor=5)
json.dump(nb, open(NB, "w", encoding="utf-8"), indent=1)
print("written", NB, len(new), "cells")
