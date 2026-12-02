"""Writes embedder_full_dahisar_colab.ipynb (next to the samf_cfog folder): the FULL pipeline on all 500 Dahisar frames with
(a) Config A alone and (b) D1 + Config A (tile scores averaged) in place of D1, everything else ours (preprocessing, adaptive K, vote,
cheap CFOG order, CFOG check, answer rules, refinement). Compared with D1 under the same preprocessing.
Needs desert_full_test_colab.ipynb next to it (its Drive / library cells are reused)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = json.load(open(ROOT.parent / "desert_full_test_colab.ipynb", encoding="utf-8"))["cells"]
NB = ROOT.parent / "embedder_full_dahisar_colab.ipynb"
cells = []
NL = chr(10)


def md(s):
    cells.append(dict(cell_type="markdown", metadata={}, source=s.strip(NL).splitlines(True)))


def code(s):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip(NL).splitlines(True)))


md("""
# Full pipeline on Dahisar with Config A: Config A alone, and D1 + Config A (scores averaged)

The retrieval comparison showed Config A putting the true place in the search list far more often than D1 (adaptive hit 0.806 against 0.672) and D1 + Config A more still (0.846);
SAMF-Swin added nothing and is dropped. This notebook runs the **whole pipeline** on all 500 Dahisar frames, to see whether that turns into points:

| run | retrieval (everything else is ours) |
|---|---|
| `configa` | Config A alone: its own whitened index, 9 query copies, smoothing, adaptive K, the vote with Config A |
| `d1_configa` | D1 and Config A each search their own whitened index; the two tile-score vectors are averaged (**avgraw**), then thinned; adaptive K and the vote use the fused scores |
| reference | D1 alone, same preprocessing: the earlier run `results/dahisar_madcow_v1/dahisar/default` (500 frames; with `PREP = "current"` it is run here instead) |

After the retrieval: A's cheap CFOG ordering, B's whole-frame CFOG check, answer rules, pose refinement (>= 300 m), exactly as in the D1 pipeline.

**Preprocessing (`PREP`):** `"madcow"` = our new chain (Restormer -> MaDCoW with its map kept, Wallis -> ortho), the one the D1 reference run used, so the reference exists and needs no rerun.
Set `"current"` for the plain ortho + 1-99 % stretch (the retrieval comparison used that); the notebook then also runs D1 alone.

**Time (T4):** setup ~10 min; each run ~1.5 h with `madcow` (~1 h with `current`); two runs (three with `current`). Everything is written frame by frame to Drive; after a disconnect run the cells again.
The retrieval models cost about 0.1-0.25 s per frame more than D1 alone, and the vote crops cost that again per crop.

**Needs on Drive (`newdataet1`):** the new `samf_cfog_code.zip`; `models/configA_ckpt_best.zip`; the Config A index `dahisar/index_r5000_configA` (built by the comparison notebook); the D1 checkpoint and
index; `restormer_thermal_merged.pth` (for `madcow`); the Dahisar files; for `madcow` the reference run `results/dahisar_madcow_v1/dahisar/default`.
""")
md("## 1. Settings")
code("""
DRIVE    = "/content/drive/MyDrive/newdataet1"
CODE_ZIP = f"{DRIVE}/samf_cfog_code.zip"
CKPT     = "/content/drive/MyDrive/samf-colab/runs/D1/thermal-uav-paired/best_model.pth"          # D1
CONFIGA_CKPT  = f"{DRIVE}/models/configA_ckpt_best.zip"
INDEX_CONFIGA = f"{DRIVE}/dahisar/index_r5000_configA"
RESTORMER_W   = f"{DRIVE}/restormer_thermal_merged.pth"

PREP = "madcow"            # "madcow": Restormer -> MaDCoW -> ortho (our new preprocessing; the D1 reference exists)   |   "current": plain ortho + stretch
DATASETS = ["dahisar"]
ALT_MAX  = 500.0
OFFSET_M, SEED, RADIUS_M = 5000.0, 0, 5000.0
RESULTS  = f"{DRIVE}/results/embedder_full_dahisar_{PREP}"
REFERENCE = f"{DRIVE}/results/dahisar_madcow_v1/dahisar/default"        # D1 alone, new preprocessing, 500 frames
WORK = "/content/samf_cfog"

EXTRA_CFG = dict(prep_mode="madcow", restormer_ckpt=RESTORMER_W, wallis=True, dem_path="", budget_after_prep=True) if PREP == "madcow" else {}
EXTRA_CFG.update(configa_ckpt=CONFIGA_CKPT, index_configa=INDEX_CONFIGA)
RUN_D1 = (PREP != "madcow")          # D1 alone is run here only when there is no reference for this preprocessing
""")
md("## 2. Drive, GPU")
cells.append(OLD[4])
code("""
need = [CONFIGA_CKPT, f"{INDEX_CONFIGA}/manifest.json", f"{INDEX_CONFIGA}/whiten_d1024.npz", f"{DRIVE}/dahisar/index_r5000/manifest.json"]
if PREP == "madcow":
    need += [RESTORMER_W, f"{REFERENCE}/predictions.csv", f"{REFERENCE}/candidates.jsonl"]
for f in need:
    print(("OK      " if os.path.exists(f) else "MISSING ") + f)
assert all(os.path.exists(f) for f in need), "something is missing"
""")
md("## 3. Libraries, code, helpers")
lib = "".join(OLD[6]["source"])
old = "!pip -q install rasterio pyproj timm==1.0.22 faiss-cpu einops"
assert old in lib
lib = lib.replace(old, old + " peft" + NL + "!pip -q uninstall -y torchao      # Colab's torchao is older than peft needs; peft skips it when it is absent")
old = 'json.dump(dict(samf_ckpt=CKPT, index_dir=c["index"], radius_m=RADIUS_M, device="cuda", batch=64), open(cfg, "w"), indent=1)'
assert old in lib
lib = lib.replace(old, 'json.dump(dict(samf_ckpt=CKPT, index_dir=c["index"], radius_m=RADIUS_M, device="cuda", batch=64, **EXTRA_CFG), open(cfg, "w"), indent=1)')
cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=lib.splitlines(True)))
code("""
import cv2, torch, peft
print("opencv", cv2.__version__, "| torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| peft", peft.__version__)
""")
md("## Dahisar: set up (unzip maps and frames, map overviews, moved starts) - ~10 min")
code("""
D = setup_dataset("dahisar")
""")
md("### Configs of the runs, and a helper that runs one of them")
code("""
base = json.load(open(D["cfg"]))
cfgs = {"configa":    dict(base, retrieval_models=["configa"]),
        "d1_configa": dict(base, retrieval_models=["d1", "configa"], fusion="avgraw")}
if RUN_D1:
    cfgs["d1"] = dict(base)
for k, c in cfgs.items():
    json.dump(c, open(f"{WORK}/cfg_{k}.json", "w"), indent=1)
print("runs:", list(cfgs), "| preprocessing:", PREP)

def run_cfg(name, n, out):
    sh(f"python -m pipeline.variants --images {D['images']} --meta {D['meta']} --map {D['maps']} --config {WORK}/cfg_{name}.json "
       f"--out-root {out} --variants default --n {n} --alt-max {ALT_MAX}")
""")
md("### Smoke test: 6 frames per run (~4 min each: loading the models and indexes, then the frames). Look for 'error:' reasons, the status counts and the seconds")
code("""
import pandas as pd
for name in cfgs:
    run_cfg(name, 6, f"{RESULTS}/smoke_{name}")
    p = pd.read_csv(f"{RESULTS}/smoke_{name}/default/predictions.csv")
    print(f"[{name}]", p.status.value_counts().to_dict(), "| reasons:", p.reason.fillna("").value_counts().head(4).to_dict(),
          "| size_m:", p.size_m.tolist(), "| total_s:", p.total_s.round(1).tolist())
""")
md("### Full run 1: Config A alone, all 500 frames (resumable)")
code("""
run_cfg("configa", 0, f"{RESULTS}/run_configa")
""")
md("### Full run 2: D1 + Config A, tile scores averaged, all 500 frames (resumable)")
code("""
run_cfg("d1_configa", 0, f"{RESULTS}/run_d1_configa")
""")
md("### Full run 3 (only when PREP = 'current'): D1 alone for the reference")
code("""
if RUN_D1:
    run_cfg("d1", 0, f"{RESULTS}/run_d1")
else:
    print("skipped: the reference run is", REFERENCE)
""")
md("### The tables: base = D1 alone, then Config A, then D1 + Config A (paired on the same frames)")
code("""
root = f"{RESULTS}/compare"
os.makedirs(root, exist_ok=True)
shutil.copytree(REFERENCE if not RUN_D1 else f"{RESULTS}/run_d1/default", f"{root}/base", dirs_exist_ok=True)
for k in ("configa", "d1_configa"):
    shutil.copytree(f"{RESULTS}/run_{k}/default", f"{root}/{k}", dirs_exist_ok=True)
compare(D, root)
""")
md("### Compact summary (copy this back)")
code("""
pd.set_option("display.width", 250, "display.max_columns", 40)
A = pd.read_csv(f"{root}/comparison.csv")
cols = ["band", "variant", "frames", "ps_accuracy", "vs_base", "better", "worse", "points", "s1_plus10", "s2_plus6", "s4_plus3", "s8_zero", "over8_minus20",
        "no_match", "truth_in_search", "truth_in_places", "median_s", "p90_s"]
print(A[cols].to_string(index=False))
""")
md("""
## What to send back
From `newdataet1/results/embedder_full_dahisar_<PREP>/compare/`: `comparison.csv` (and `adaptive_gap_table.csv` if present), or the output of the last cell.
If a smoke test shows `error:` reasons, send that output instead and stop there.
""")
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python"), accelerator="GPU", colab=dict(provenance=[], gpuType="T4")),
          nbformat=4, nbformat_minor=5)
json.dump(nb, open(NB, "w", encoding="utf-8"), indent=1)
print("written", NB, len(cells), "cells")
