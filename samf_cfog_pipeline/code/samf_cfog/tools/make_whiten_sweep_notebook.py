"""Writes whiten_sweep_colab.ipynb (next to the samf_cfog folder): test 1 (the eigenvalue spectrum of the map tiles), test 2 (retrieval-only sweep of the
whitening dimension) and test 3 (the minimum distance between the K places, nms fraction) for D1, Config A and D1 + Config A on Changsha, Dahisar and
Pokaran (< 500 m).
Needs desert_full_test_colab.ipynb next to it (its Drive / library cells are reused)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = json.load(open(ROOT.parent / "desert_full_test_colab.ipynb", encoding="utf-8"))["cells"]
NB = ROOT.parent / "whiten_sweep_colab.ipynb"
cells = []
NL = chr(10)


def md(s):
    cells.append(dict(cell_type="markdown", metadata={}, source=s.strip(NL).splitlines(True)))


def code(s):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip(NL).splitlines(True)))


md("""
# How many whitening directions to keep? Test 1 (the spectrum), test 2 (retrieval sweep), test 3 (the minimum distance between places)

The whitening keeps the top `whiten_dim` = 1024 directions of each model's map tiles. 1024 was picked by hand (a 256 against 1024 comparison on Pokaran); 512 and 2048 were never run. Two tests, no truth in the first:

**Test 1, the spectrum (map tiles only, minutes).** Per model, site and tile size: the eigenvalue spectrum of the map tiles, the variance explained at 256 / 512 / 1024 / 2048 directions, the directions needed for 90 / 95 / 99 % of the variance,
the effective rank, and the Gavish-Donoho optimal hard-threshold rank (the number of directions above the noise level; an indicative formula, not exact for embeddings).

**Test 2, the retrieval sweep.** The same retrieval-only table as the first embedder comparison (truth in the top 8 / 25 / 50 places, the adaptive-K hit rate) for `whiten_dim` in 256 / 512 / 1024 / 2048, for **D1, Config A and D1 + Config A**
(per-tile scores averaged). The tile indexes are **not rebuilt**: only the whitening is learned again (cached as `whiten_d<dim>.npz` next to each index). Plain preprocessing (ortho + stretch), so no Restormer is needed.

**Test 3, the minimum distance between the K places (`nms_frac`, default 0.5, never tuned).** Re-thins the same scores with 0.4 / 0.5 / 0.6 / 0.7 (see the cells at the end).

**Sites:** Changsha (500 frames), Dahisar (500), Pokaran below 500 m (178). Set `SITES` to run some of them. Everything is written to Drive; each stage skips what is finished.
**Time (T4):** Changsha about 30 min in all; Dahisar about 45 min; Pokaran about 1-1.5 h (8 GB index loaded for each dimension from Drive, run in two passes to fit the GPU). About 2.5-3 h for all three.
**Needs on Drive (`newdataet1`):** the new `samf_cfog_code.zip` (with `pipeline/whiten_sweep.py`); the D1 checkpoint; `models/configA_ckpt_best.zip`; for each site its map, frames, D1 index and Config A index
(Changsha: `changsha/` files as before + `index_d1`, `index_configA`; Dahisar: `dahisar/index_r5000`, `index_r5000_configA`; Pokaran: `index_r5000`, `index_r5000_configA_lt500`).

**How to read it:** if the curve of hit rate against dimension is flat (within 1-2 points), the number does not matter. If it is not, compare the best dimension with the spectrum (the noise-edge rank): if they track each other, a map-only rule can pick the number for any new map.
""")
md("## 1. Settings")
code("""
DRIVE    = "/content/drive/MyDrive/newdataet1"
CODE_ZIP = f"{DRIVE}/samf_cfog_code.zip"
CKPT     = "/content/drive/MyDrive/samf-colab/runs/D1/thermal-uav-paired/best_model.pth"          # D1
CONFIGA_CKPT = f"{DRIVE}/models/configA_ckpt_best.zip"

SITES = ["changsha", "dahisar", "pokaran"]                 # the sites to run (any subset)
DIMS = "256,512,1024,2048"
DIM_GROUPS = {"changsha": [DIMS], "dahisar": [DIMS], "pokaran": ["256,512", "1024,2048"]}   # Pokaran's raw D1 index is 8 GB: two passes keep the GPU memory in bounds
SMOKE_N = 12                                               # frames of the smoke test per site
RESULTS = f"{DRIVE}/results/whiten_sweep"

# Changsha (as in the Changsha notebook)
CH = f"{DRIVE}/changsha"
BAND_DRIVE, JSON_SAMPLE, FRAMES_DRIVE = f"{CH}/BAND_gray.tif", f"{CH}/test_Thermal_sample500.json", f"{CH}/test_frames"
SCALE = 0.25
# Dahisar / Pokaran (as in the earlier notebooks)
OFFSET_M, SEED, RADIUS_M = 5000.0, 0, 5000.0
ALT_MAX = 1000.0
LOC  = "/content/changsha"
WORK = "/content/samf_cfog"
""")
md("## 2. Drive, GPU")
cells.append(OLD[4])
code("""
need = [CONFIGA_CKPT]
if "changsha" in SITES:
    need += [BAND_DRIVE, JSON_SAMPLE, f"{CH}/index_d1/manifest.json", f"{CH}/index_configA/manifest.json"]
if "dahisar" in SITES:
    need += [f"{DRIVE}/dahisar/index_r5000/manifest.json", f"{DRIVE}/dahisar/index_r5000_configA/manifest.json"]
if "pokaran" in SITES:
    need += [f"{DRIVE}/index_r5000/manifest.json", f"{DRIVE}/index_r5000_configA_lt500/manifest.json"]
for f in need:
    print(("OK      " if os.path.exists(f) else "MISSING ") + f)
assert all(os.path.exists(f) for f in need), "something is missing"
""")
md("## 3. Libraries, code, helpers")
lib = "".join(OLD[6]["source"])
old = "!pip -q install rasterio pyproj timm==1.0.22 faiss-cpu einops"
assert old in lib
lib = lib.replace(old, old + " peft" + NL + "!pip -q uninstall -y torchao      # Colab's torchao is older than peft needs; peft skips it when it is absent")
cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=lib.splitlines(True)))
code("""
import sys, cv2, torch, peft
import pandas as pd, numpy as np
print("opencv", cv2.__version__, "| torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| peft", peft.__version__)
S = {}          # per site: maps, images, meta, cfg, idx_d1, idx_ca, alt_max, out
""")
md("## 4. Set up the sites (unzip maps and frames, moved starts). Changsha is the quickest")
md("### Changsha (the grey map, the 500 frames shrunk to 320 x 256, the moved starts)")
code("""
if "changsha" in SITES:
    os.makedirs(LOC, exist_ok=True)
    BAND = f"{LOC}/BAND.tif"
    if not os.path.exists(BAND):
        shutil.copy(BAND_DRIVE, BAND)
    sh(f"python -m prep.overviews {BAND}")
    META0, META = f"{WORK}/changsha_meta0.csv", f"{WORK}/changsha_meta_moved.csv"
    assert sh(f"python -m pipeline.convert_changsha meta --json {JSON_SAMPLE} --scale {SCALE} --out {META0}") == 0
    assert sh(f"python -m pipeline.make_offset --meta {META0} --offset-m {OFFSET_M} --seed {SEED} --out {META}") == 0
    FR_RAW, FR = f"{LOC}/frames_raw", f"{LOC}/frames"
    os.makedirs(FR_RAW, exist_ok=True)
    for fn in os.listdir(FRAMES_DRIVE):
        if not os.path.exists(f"{FR_RAW}/{fn}"):
            shutil.copy(f"{FRAMES_DRIVE}/{fn}", f"{FR_RAW}/{fn}")
    assert sh(f"python -m pipeline.convert_changsha frames --src {FR_RAW} --dst {FR} --scale {SCALE}") == 0
    cfg = f"{WORK}/cfg_changsha_d1.json"
    json.dump(dict(samf_ckpt=CKPT, index_dir=f"{CH}/index_d1", radius_m=RADIUS_M, device="cuda", batch=64), open(cfg, "w"), indent=1)
    S["changsha"] = dict(maps=BAND, images=FR, meta=META, cfg=cfg, idx_d1=f"{CH}/index_d1", idx_ca=f"{CH}/index_configA", alt_max=1000.0, out=f"{RESULTS}/changsha")
    print("changsha ready:", len(pd.read_csv(META)), "frames")
""")
md("### Dahisar (~10 min: two maps)")
code("""
if "dahisar" in SITES:
    D = setup_dataset("dahisar")
    S["dahisar"] = dict(maps=D["maps"], images=D["images"], meta=D["meta"], cfg=D["cfg"], idx_d1=DS["dahisar"]["index"],
                        idx_ca=f"{DRIVE}/dahisar/index_r5000_configA", alt_max=500.0, out=f"{RESULTS}/dahisar")
""")
md("### Pokaran (~15-20 min: four maps, frames below 500 m are evaluated)")
code("""
if "pokaran" in SITES:
    D = setup_dataset("desert")
    S["pokaran"] = dict(maps=D["maps"], images=D["images"], meta=D["meta"], cfg=D["cfg"], idx_d1=DS["desert"]["index"],
                        idx_ca=f"{DRIVE}/index_r5000_configA_lt500", alt_max=500.0, out=f"{RESULTS}/pokaran")
print({k: (v["idx_d1"], v["idx_ca"]) for k, v in S.items()})
""")
md("## TEST 1: the spectrum of the map tiles (no truth, no frames)")
code("""
for name in SITES:
    s = S[name]
    os.makedirs(s["out"], exist_ok=True)
    if os.path.exists(f"{s['out']}/spectrum_{name}.csv"):
        print(name, "spectrum already done")
        continue
    print("=====", name)
    sh(f"python -m pipeline.whiten_sweep spectrum --index-d1 {s['idx_d1']} --index-configa {s['idx_ca']} --config {s['cfg']} --out {s['out']} --site {name}")
""")
md("### The spectrum summary and the curves (copy the table back)")
code("""
import matplotlib.pyplot as plt
pd.set_option("display.width", 250, "display.max_columns", 40)
T = pd.concat([pd.read_csv(f"{S[n]['out']}/spectrum_{n}.csv") for n in SITES])
cols = ["site", "model", "size_m", "n_tiles", "d", "k_var90", "k_var95", "k_var99", "var@256", "var@512", "var@1024", "var@2048", "eff_rank", "rank_GD"]
print(T[cols].round(3).to_string(index=False))
T.to_csv(f"{RESULTS}/spectrum_all.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for j, model in enumerate(("d1", "configa")):
    for n in SITES:
        z = np.load(f"{S[n]['out']}/spectrum_{n}_{model}.npz")
        key = "L160" if "L160" in z.files else z.files[0]
        lam = z[key]
        ax[j].loglog(np.arange(1, len(lam) + 1), lam / lam[0], label=f"{n} ({key[1:]} m)")
    for k in (256, 512, 1024, 2048):
        ax[j].axvline(k, color="grey", lw=0.5, ls=":")
    ax[j].set_title(f"{model}: eigenvalues / the largest"); ax[j].set_xlabel("direction"); ax[j].legend()
plt.tight_layout(); plt.savefig(f"{RESULTS}/spectrum_curves.png", dpi=120); plt.show()
""")
md("## TEST 2: the retrieval sweep (D1, Config A, D1 + Config A at 256 / 512 / 1024 / 2048 directions)")
md("### Smoke test: 12 frames per site (~5-8 min per site: loads the models and the indexes four times). Look for errors and a sensible table")
code("""
for name in SITES:
    s = S[name]
    for g in DIM_GROUPS[name]:
        o = f"{s['out']}/smoke_{g.replace(',', '_')}"
        if os.path.exists(f"{o}/sweep_table.csv"):
            print(name, g, "smoke already done"); continue
        print("=====", name, g)
        sh(f"python -m pipeline.whiten_sweep eval --images {s['images']} --meta {s['meta']} --map {s['maps']} --config {s['cfg']} "
           f"--configa-ckpt {CONFIGA_CKPT} --index-configa {s['idx_ca']} --dims {g} --out {o} --n {SMOKE_N} --alt-max {s['alt_max']}")
""")
md("### The full sweep (resumable per site and pass; each pass writes `sweep_<dims>/sweep_table.csv`)")
code("""
for name in SITES:
    s = S[name]
    for g in DIM_GROUPS[name]:
        o = f"{s['out']}/sweep_{g.replace(',', '_')}"
        if os.path.exists(f"{o}/sweep_table.csv"):
            print(name, g, "already done"); continue
        print("=====", name, g)
        sh(f"python -m pipeline.whiten_sweep eval --images {s['images']} --meta {s['meta']} --map {s['maps']} --config {s['cfg']} "
           f"--configa-ckpt {CONFIGA_CKPT} --index-configa {s['idx_ca']} --dims {g} --out {o} --alt-max {s['alt_max']}")
""")
md("### The result tables (copy this back): model x dimension per site, the best dimension, and which dimensions are within 1 point of the best")
code("""
rows = []
for name in SITES:
    for g in DIM_GROUPS[name]:
        t = pd.read_csv(f"{S[name]['out']}/sweep_{g.replace(',', '_')}/sweep_table.csv")
        rows.append(t[t.band == "ALL"].assign(site=name))
A = pd.concat(rows)
A.to_csv(f"{RESULTS}/sweep_all.csv", index=False)
order = ["d1", "configa", "d1+configa"]
for col in ("adaptive_hit", "top25", "top8", "top50"):
    print(f"\\n===== {col} =====")
    P = A.pivot_table(index=["site", "model"], columns="dim", values=col)
    P = P.reindex(pd.MultiIndex.from_product([SITES, order], names=["site", "model"]))
    P["best_dim"] = P.idxmax(axis=1)
    P["within_1pt"] = P.drop(columns="best_dim").apply(lambda r: [int(c) for c in r.index if r[c] >= r.max() - 0.01], axis=1)
    print(P.round(3).to_string())
print("\\n===== mean over the sites (adaptive_hit) =====")
M = A.pivot_table(index="model", columns="dim", values="adaptive_hit", aggfunc="mean").reindex(order)
print(M.round(3).to_string())
frames = A.groupby("site").frames.first().to_dict(); print("frames per site:", frames)
""")
md("## TEST 3: the minimum distance between the K places (nms fraction 0.4 / 0.5 / 0.6 / 0.7)")
md("""
Tiles overlap by 60 % (step 0.4 x L). The K places are made by going down the score list and keeping a tile only if it is more than `nms_frac` x L from every kept tile (default 0.5, never tuned). Sideways neighbours (0.4 L) are
suppressed, but the diagonal neighbours (0.57 L) are not, so one strong place can fill several of the K slots. This test re-thins the same scores with 0.4 / 0.5 / 0.6 / 0.7 (whitening 1024, models and scores fixed; nothing is re-embedded)
and reports: truth in the top 8 / 25 / 50, the adaptive-K hit, how many frames keep 8 (the lead of the best over the second hit changes with the thinning), and how many near-duplicates the first 8 contain.
**Smoke test first:** set `NMS_N = 12`; then `NMS_N = 0` for all frames (about 5 min on Changsha, 10 min on Dahisar, 15 min on Pokaran).
""")
code("""
NMS = "0.4,0.5,0.6,0.7"
NMS_N = 12            # 12 = smoke test, 0 = all frames
tag = "nms_smoke" if NMS_N else "nms"
for name in SITES:
    s = S[name]
    o = f"{s['out']}/{tag}"
    if os.path.exists(f"{o}/nms_table.csv"):
        print(name, tag, "already done"); continue
    print("=====", name, tag)
    sh(f"python -m pipeline.whiten_sweep nms --images {s['images']} --meta {s['meta']} --map {s['maps']} --config {s['cfg']} "
       f"--configa-ckpt {CONFIGA_CKPT} --index-configa {s['idx_ca']} --dim 1024 --nms {NMS} --out {o} --n {NMS_N} --alt-max {s['alt_max']}")
""")
md("### The nms tables (copy this back): model x fraction per site")
code("""
rows = []
for name in SITES:
    t = pd.read_csv(f"{S[name]['out']}/{tag}/nms_table.csv")
    rows.append(t[t.band == "ALL"].assign(site=name))
N = pd.concat(rows)
N.to_csv(f"{RESULTS}/{tag}_all.csv", index=False)
order = ["d1", "configa", "d1+configa"]
for col in ("top8", "top25", "top50", "adaptive_hit", "share_k8", "dup_in_top8", "n_hits"):
    print(f"\\n===== {col} =====")
    P = N.pivot_table(index=["site", "model"], columns="nms", values=col)
    print(P.reindex(pd.MultiIndex.from_product([SITES, order], names=["site", "model"])).round(3).to_string())
print("\\nframes per site:", N.groupby("site").frames.first().to_dict())
""")
md("""
## What to send back
From `newdataet1/results/whiten_sweep/`: `spectrum_all.csv`, `sweep_all.csv` (and `spectrum_curves.png`), `nms_all.csv`, or the output of the summary cells.
If a smoke test shows an error, send that output and stop there. On Pokaran, if the GPU runs out of memory, set `DIM_GROUPS["pokaran"]` to `["256", "512", "1024", "2048"]` (one dimension per pass).
""")
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python"), accelerator="GPU", colab=dict(provenance=[], gpuType="T4")),
          nbformat=4, nbformat_minor=5)
json.dump(nb, open(NB, "w", encoding="utf-8"), indent=1)
print("written", NB, len(cells), "cells")
