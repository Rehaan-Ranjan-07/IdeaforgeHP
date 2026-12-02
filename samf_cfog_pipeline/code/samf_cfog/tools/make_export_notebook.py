"""Writes D:\\ideaforge\\export_whitened_colab.ipynb: turns a raw tile index on Drive into the ready whitened index the
Jetson loads (pipeline/export_whitened.py). Needs only a GPU that fits the raw index (Colab T4); no maps.

    python tools/make_export_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT.parent / "export_whitened_colab.ipynb"
cells = []


def md(s):
    cells.append(dict(cell_type="markdown", metadata={}, source=s.strip("\n").splitlines(True)))


def code(s):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n").splitlines(True)))


md("""
# Export the whitened tile index (for the Jetson)

Turns the raw index (8192-d SAMF-D1 embeddings) into the **ready-to-run whitened index**: 1024-d fp16 embeddings per
tile size + each size's mean and projection (learned from the map's own tiles, as in the pipeline). The Jetson loads
it directly: ~1 GB for the desert (instead of ~8 GB raw), nothing to learn, nothing raw to hold in memory.

Run once per dataset (`DATASET`). **Needs:** the raw index on Drive and the new `samf_cfog_code.zip`. No maps.
**Runtime:** Colab T4, a few minutes (the whitening is read from the cache file `whiten_d1024.npz` next to the raw
index if an earlier run made it, otherwise it is learned now: ~5 min for the desert).
Send the output folder (`index_r5000_w1024`) to whoever runs the Jetson.
""")
md("## 1. Settings")
code("""
DATASET  = "desert"           # "desert" or "dahisar"
CODE_ZIP = "/content/drive/MyDrive/newdataet1/samf_cfog_code.zip"
DRIVE_DIR = {"dahisar": "/content/drive/MyDrive/newdataet1/dahisar", "desert": "/content/drive/MyDrive/newdataet1"}[DATASET]
RAW   = f"{DRIVE_DIR}/index_r5000"
OUT   = f"{DRIVE_DIR}/index_r5000_w1024"
""")
md("## 2. Drive, GPU, code")
code("""
from google.colab import drive
drive.mount("/content/drive")
import os, subprocess, zipfile
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
for f in (CODE_ZIP, f"{RAW}/manifest.json"):
    print(("OK      " if os.path.exists(f) else "MISSING ") + f)
assert os.path.exists(CODE_ZIP) and os.path.exists(f"{RAW}/manifest.json")
zipfile.ZipFile(CODE_ZIP).extractall("/content")
!pip -q install rasterio pyproj timm==1.0.22 einops
os.chdir("/content/samf_cfog")
""")
md("## 3. Export (loads the raw index on the GPU, whitens it, writes the whitened index)")
code("""
!python -m pipeline.export_whitened --index-dir {RAW} --out {OUT} 2>&1 | grep -v -i warn
""")
md("## 4. Check the result")
code("""
import json, numpy as np, glob
j = json.load(open(f"{OUT}/whitened.json"))
print("sizes:", j["sizes"], "| dim:", j["dim"], "| maps:", j["manifest"]["maps"])
for L in j["sizes"]:
    z = np.load(f"{OUT}/W{L:g}.npz")
    print(f"  size {L:6g} m: {z['xy'].shape[0]:7d} tiles, emb {z['emb'].shape} {z['emb'].dtype}")
!du -sh {OUT}
""")
md("""
Then send `index_r5000_w1024` (the whole folder) together with the code package, the checkpoint, the maps and the
moved-start CSV; the Jetson config uses `"index_dir": ".../index_r5000_w1024"`.
""")
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python"), accelerator="GPU", colab=dict(provenance=[], gpuType="T4")),
          nbformat=4, nbformat_minor=5)
json.dump(nb, open(NB, "w", encoding="utf-8"), indent=1)
print("written", NB, len(cells), "cells")
