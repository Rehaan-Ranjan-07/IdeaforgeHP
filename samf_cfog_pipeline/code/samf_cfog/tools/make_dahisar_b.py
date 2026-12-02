"""Writes D:\\ideaforge\\dahisar_B_pipeline_colab.ipynb: the current (v2) pipeline on the Dahisar dataset.
Needs notebook A's index (newdataet1/dahisar/index_r5000) and its moved-start CSV.

    python tools/make_dahisar_b.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT.parent / "dahisar_B_pipeline_colab.ipynb"
cells = []


def md(s):
    cells.append(dict(cell_type="markdown", metadata={}, source=s.strip("\n").splitlines(True)))


def code(s):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n").splitlines(True)))


md("""
# Dahisar — notebook B: the v2 pipeline (SAMF places → CFOG check, no matcher)

Same code and settings as the desert v2 run (whitening learned from THIS map's tiles on the first run, 9 query copies,
neighbour smoothing), except CFOG sizes 0.96–1.12 (the desert never needed < 1.0; a new site might).
Start positions moved up to 5 km (seed 0) — the same CSV notebook A built the index for.

**Needs:** notebook A finished (`newdataet1/dahisar/index_r5000`, `dahisar_meta_off5000_s0.csv`).
**Runtime:** T4. Setup ~15 min if the session is new; then ~5–10 s per frame (500 frames ≈ 45–80 min).
Results are written frame by frame to Drive; after a disconnect run all cells again and it continues.
""")
md("## 1. Settings")
code("""
DRIVE_DIR = "/content/drive/MyDrive/newdataet1/dahisar"
CODE_ZIP  = "/content/drive/MyDrive/newdataet1/samf_cfog_code.zip"
CKPT      = "/content/drive/MyDrive/samf-colab/runs/D1/thermal-uav-paired/best_model.pth"
MAP_ZIPS  = ["268234931.zip", "268234921.zip"]   # same order as notebook A
D1_ZIP    = "d1.zip"
OFFSET_M, SEED, RADIUS_M = 5000.0, 0, 5000.0
N_TEST    = 20

INDEX_DIR = f"{DRIVE_DIR}/index_r5000"
META_NAME = f"dahisar_meta_off{int(OFFSET_M)}_s{SEED}.csv"     # written by notebook A
OUT_DIR   = f"{DRIVE_DIR}/results"
RUN_NAME  = f"samfcfog_v3_off{int(OFFSET_M)}_s{SEED}"
WORK, DATA = "/content/samf_cfog", "/content/data_dahisar"
""")
md("## 2. Drive, GPU, inputs")
code("""
from google.colab import drive
drive.mount("/content/drive")
import os, subprocess, json
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
need = [CODE_ZIP, CKPT, f"{INDEX_DIR}/manifest.json", f"{DRIVE_DIR}/{META_NAME}"] + [f"{DRIVE_DIR}/{z}" for z in [*MAP_ZIPS, D1_ZIP]]
for f in need:
    print(("OK      " if os.path.exists(f) else "MISSING ") + f)
assert all(os.path.exists(f) for f in need), "something is missing (did notebook A finish?)"
m = json.load(open(f"{INDEX_DIR}/manifest.json")); print("index sizes:", m["sizes"])
""")
md("## 3. Libraries")
code("!pip -q install rasterio pyproj timm==1.0.22 faiss-cpu einops")
md("## 4. Unzip code, maps, frames (skips what is already there)")
code("""
import zipfile, glob, time
os.makedirs(DATA, exist_ok=True)
def unzip(src, dst, force=False):
    z = zipfile.ZipFile(src)
    ok = all(os.path.exists(os.path.join(dst, i.filename)) and os.path.getsize(os.path.join(dst, i.filename)) >= i.file_size
             for i in z.infolist() if not i.is_dir())
    if ok and not force:
        print("have", os.path.basename(src)); return
    t = time.time(); z.extractall(dst); print(f"unzipped {os.path.basename(src)} in {time.time()-t:.0f} s")
unzip(CODE_ZIP, "/content", force=True)
for z in MAP_ZIPS:
    unzip(f"{DRIVE_DIR}/{z}", DATA)
unzip(f"{DRIVE_DIR}/{D1_ZIP}", f"{DATA}/d1")
MAPS = ",".join(f"{DATA}/{z.replace('.zip','')}/BAND.tif" for z in MAP_ZIPS)
IMAGES = f"{DATA}/d1/images"
print("frames:", len(glob.glob(f"{IMAGES}/*.png")))
os.chdir(WORK)
""")
md("## 5. Map overviews (skip if this session ran notebook A; v3 needs no DEM)")
code("""
!python -m prep.overviews {MAPS}
""")
md("## 6. Moved starts (notebook A's CSV) and run settings")
code("""
import shutil
META = f"{WORK}/{META_NAME}"
shutil.copy(f"{DRIVE_DIR}/{META_NAME}", META)
os.makedirs(OUT_DIR, exist_ok=True)
json.dump(dict(samf_ckpt=CKPT, index_dir=INDEX_DIR, radius_m=RADIUS_M, device="cuda", batch=64),
          open(f"{WORK}/run_config.json", "w"), indent=1)
print(open(f"{WORK}/run_config.json").read())
""")
md("## 7. Quick look: 20 frames spread over altitude + score (the first run also learns the whitening, a few min)")
code("""
TEST = f"{OUT_DIR}/{RUN_NAME}_n{N_TEST}"
!python -m pipeline.final --images {IMAGES} --meta {META} --map {MAPS} --config {WORK}/run_config.json --out {TEST} --n {N_TEST} 2>&1 | grep -v -i warn
!python -m pipeline.score --run {TEST} --meta {META} --map {MAPS} 2>&1 | grep -v -i warn
""")
md("## 8. All 500 frames (resumes after a disconnect)")
code("""
RUN = f"{OUT_DIR}/{RUN_NAME}"
!python -m pipeline.final --images {IMAGES} --meta {META} --map {MAPS} --config {WORK}/run_config.json --out {RUN} 2>&1 | grep -v -i warn
""")
md("## 9. Score")
code("!python -m pipeline.score --run {RUN} --meta {META} --map {MAPS} 2>&1 | grep -v -i warn")
md("""
## Reading it
Compare with the desert v2 run at the same heights (all Dahisar frames are 100–350 m):
0–250 m: ps_accuracy 0.48, answered 67 %, within 1σ 30 %; 250–500 m: 0.71, 88 %, 55 %; 0 wrong overall.
Watch `wrong_over_8sigma` first (the answer rules were tuned on the desert), then `recall` (`cfog` = truth among the
checked places) and `seconds_median`. Send `predictions.csv` from `newdataet1/dahisar/results/...` for the full analysis.
""")

nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python"), accelerator="GPU", colab=dict(provenance=[], gpuType="T4")),
          nbformat=4, nbformat_minor=5)
json.dump(nb, open(NB, "w", encoding="utf-8"), indent=1)
print("written", NB, len(cells), "cells")
