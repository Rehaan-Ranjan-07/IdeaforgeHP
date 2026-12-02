"""Writes embedder_compare_dahisar_colab.ipynb (next to the samf_cfog folder): is it worth replacing D1 by SAMF-Swin + Config A?
Builds the Swin and the Config A tile index for Dahisar, then compares retrieval (the true place in the search list) of
D1 alone / Swin + Config A / D1 + Swin + Config A, with our retrieval strategies (whitening, 9 copies, smoothing, adaptive K).
Needs desert_full_test_colab.ipynb next to it (its Drive / library cells are reused)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = json.load(open(ROOT.parent / "desert_full_test_colab.ipynb", encoding="utf-8"))["cells"]
NB = ROOT.parent / "embedder_compare_dahisar_colab.ipynb"
cells = []
NL = chr(10)


def md(s):
    cells.append(dict(cell_type="markdown", metadata={}, source=s.strip(NL).splitlines(True)))


def code(s):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip(NL).splitlines(True)))


md("""
# Embedder comparison on Dahisar: D1 alone vs SAMF-Swin + Config A vs D1 + SAMF-Swin + Config A (retrieval level)

Question: is it worth replacing D1 with the other team's two models? Retrieval only (no CFOG check): **how often is the true place in the search list**, by height band
and tile size, and what the query embedding costs per frame. Our retrieval strategies are applied to every model: whitening (per model, learned from its own tiles),
9 query copies (headings -3/0/+3 deg x sizes 1.00/1.05/1.10), neighbour smoothing, adaptive K (8 or 50 hits at gap 0.04).

Rows of the table: each model alone (reference), and the fusions **Swin + Config A** and **D1 + Swin + Config A**, each three ways: **rrf** (each model's shortlist merged by reciprocal
rank, their way), **avgz** (per-tile scores z-scored per model, then averaged), **avgraw** (the whitened cosines averaged as they are).

**Steps:** setup (Dahisar maps, ~10 min) -> model checks (a minute) -> **build the Swin tile index** and **the Config A tile index** for Dahisar (about 150k tiles each; resumable; the
progress lines show tiles per second) -> retrieval table on 12 frames (smoke) -> on all 500 frames.

**Preprocessing:** the plain path (ortho at the camera's own ground pixel + 1-99 % stretch). The three models were trained on plain stretch. Starts: our moved starts (up to 5 km),
the same as the D1 index was built for.

**Time (T4):** ~10 min setup + the two indexes (unknown, ~40-100 min together; measured by the notebook) + ~15-25 min for the 500-frame table.

**Needs on Drive (`newdataet1`):** the new `samf_cfog_code.zip`; `models/samf_swin_best_model.pth`; `models/configA_ckpt_best.zip`; the D1 checkpoint; the Dahisar files as before
(maps, `d1.zip`, moved-start CSV, the D1 index `dahisar/index_r5000`). Config A's DINOv2 backbone is downloaded by `torch.hub` (needs Colab's internet).
""")
md("## 1. Settings")
code("""
DRIVE    = "/content/drive/MyDrive/newdataet1"
CODE_ZIP = f"{DRIVE}/samf_cfog_code.zip"
CKPT     = "/content/drive/MyDrive/samf-colab/runs/D1/thermal-uav-paired/best_model.pth"          # D1
SWIN_CKPT    = f"{DRIVE}/models/samf_swin_best_model.pth"
CONFIGA_CKPT = f"{DRIVE}/models/configA_ckpt_best.zip"                                            # a torch file whatever its extension

DATASETS = ["dahisar"]
ALT_MAX  = 500.0
OFFSET_M, SEED, RADIUS_M = 5000.0, 0, 5000.0
RESULTS  = f"{DRIVE}/results/embedder_compare_dahisar"
INDEX_SWIN    = f"{DRIVE}/dahisar/index_r5000_swin"
INDEX_CONFIGA = f"{DRIVE}/dahisar/index_r5000_configA"
WORK = "/content/samf_cfog"
""")
md("## 2. Drive, GPU")
cells.append(OLD[4])
code("""
for f in (SWIN_CKPT, CONFIGA_CKPT, f"{DRIVE}/dahisar/index_r5000/manifest.json"):
    print(("OK      " if os.path.exists(f) else "MISSING ") + f)
assert os.path.exists(SWIN_CKPT) and os.path.exists(CONFIGA_CKPT), "upload the two checkpoints to newdataet1/models/"
""")
md("## 3. Libraries, code, helpers")
lib = "".join(OLD[6]["source"])
old = "!pip -q install rasterio pyproj timm==1.0.22 faiss-cpu einops"
assert old in lib
lib = lib.replace(old, old + " peft" + chr(10) + "!pip -q uninstall -y torchao      # Colab's torchao 0.10 is older than peft needs; peft skips it when it is absent")
cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=lib.splitlines(True)))
code("""
import cv2, torch, peft
print("opencv", cv2.__version__, "| torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| peft", peft.__version__)
""")
md("## Dahisar: set up (unzip maps and frames, map overviews, moved starts) - ~10 min")
code("""
D = setup_dataset("dahisar")
""")
md("### Configs for the three models, then a check of each model (loads it, embeds 16 random images: dim, norm, ms per image). Must print OK three times")
code("""
base = json.load(open(D["cfg"]))
json.dump(dict(base, embedder="swin", input_px=256, swin_ckpt=SWIN_CKPT, index_dir=INDEX_SWIN), open(f"{WORK}/cfg_swin.json", "w"), indent=1)
json.dump(dict(base, embedder="configa", input_px=224, configa_ckpt=CONFIGA_CKPT, index_dir=INDEX_CONFIGA), open(f"{WORK}/cfg_configa.json", "w"), indent=1)
for name, cfg in (("d1", D["cfg"]), ("swin", f"{WORK}/cfg_swin.json"), ("configa", f"{WORK}/cfg_configa.json")):
    sh(f"python -m pipeline.embedders --config {cfg} --embedder {name}")
""")
md("### Build the SAMF-Swin tile index for Dahisar (resumable; watch the tiles per second)")
code("""
sh(f"python -m pipeline.build_index --map {D['maps']} --meta {D['meta']} --config {WORK}/cfg_swin.json --max-size 640")
""")
md("### Build the Config A tile index for Dahisar (resumable)")
code("""
sh(f"python -m pipeline.build_index --map {D['maps']} --meta {D['meta']} --config {WORK}/cfg_configa.json --max-size 640")
""")
md("### The three indexes side by side (tiles per size must be about the same; dim 8192 / 8192 / 2304)")
code("""
import numpy as np
for name, d in (("d1", f"{DRIVE}/dahisar/index_r5000"), ("swin", INDEX_SWIN), ("configa", INDEX_CONFIGA)):
    m = json.load(open(f"{d}/manifest.json"))
    n = {}
    for L in m["sizes"]:
        n[L] = sum(len(np.load(f)["xy"]) for f in sorted(glob.glob(f"{d}/L{L:g}*.npz")))
    print(name, "dim", m.get("dim", 8192), "| sizes and tiles:", n)
""")
md("### Retrieval table, smoke test: 12 frames spread over altitude (~5 min, includes loading the three models and indexes)")
code("""
import numpy as np
sh(f"python -m pipeline.retrieval_eval --images {D['images']} --meta {D['meta']} --map {D['maps']} --config {D['cfg']} "
   f"--swin-ckpt {SWIN_CKPT} --index-swin {INDEX_SWIN} --configa-ckpt {CONFIGA_CKPT} --index-configa {INDEX_CONFIGA} "
   f"--out {RESULTS}/smoke --n 12")
""")
md("### Retrieval table: all 500 frames")
code("""
sh(f"python -m pipeline.retrieval_eval --images {D['images']} --meta {D['meta']} --map {D['maps']} --config {D['cfg']} "
   f"--swin-ckpt {SWIN_CKPT} --index-swin {INDEX_SWIN} --configa-ckpt {CONFIGA_CKPT} --index-configa {INDEX_CONFIGA} "
   f"--out {RESULTS}/full")
""")
md("### The result file (copy this back)")
code("""
import pandas as pd
pd.set_option("display.width", 250, "display.max_columns", 30)
T = pd.read_csv(f"{RESULTS}/full/retrieval_table.csv")
print(T[T.band == "ALL FRAMES"].drop(columns=["band"]).to_string(index=False))
print()
print(T[T.band != "ALL FRAMES"].pivot_table(index="combo", columns="band", values="top25", sort=False).to_string())
""")
md("""
## What to send back
From `newdataet1/results/embedder_compare_dahisar/full/`: `retrieval_table.csv` and `retrieval_frames.csv` (or the output of the last cell and of the full run above it).
If a model check or an index build fails, send that output instead.
""")
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python"), accelerator="GPU", colab=dict(provenance=[], gpuType="T4")),
          nbformat=4, nbformat_minor=5)
json.dump(nb, open(NB, "w", encoding="utf-8"), indent=1)
print("written", NB, len(cells), "cells")
