"""Writes D:\\ideaforge\\samf_cfog_colab.ipynb (the SAMF -> CFOG-check pipeline on Colab) and the code zip
D:\\ideaforge\\samf_cfog_code.zip (everything under samf_cfog/ except dem/, caches and results).

    python tools/make_notebook.py
"""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT.parent / "samf_cfog_colab.ipynb"
ZIP = ROOT.parent / "samf_cfog_code.zip"
cells = []


def md(s):
    cells.append(dict(cell_type="markdown", metadata={}, source=s.strip("\n").splitlines(True)))


def code(s):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[],
                      source=s.strip("\n").splitlines(True)))


md("""
# SAMF places → B's CFOG check (no matcher), start moved up to 5 km

```
raw UAV frame + metadata (start position moved up to 5 km from the truth, fixed seed)
 → preprocessing (B's lens + raw attitude + DEM height → one flattening at the frame's own ground pixel)
 → SAMF-D1: search of the stored tiles (5 km circle) + multi-crop vote → ~50 places
 → order the places with A's cheap CFOG pass (drops nothing)
 → every place: the WHOLE flattened frame vs a map window at the frame's own ground pixel
   (footprint + max(60 m, 0.3 × tile size)), headings −12…12°, sizes 0.96/1/1.04 × DEM height there
   (early stop once one place clearly wins; no new check after 8.5 s)
 → B's 5 km answer rules (score, lead over the runner-up, 4-part test) → lat/lon or "no match"
```

**Needs on Drive (`DRIVE_DIR`):** the 4 map zips, `d1.zip`, `samf_cfog_code.zip`, the tile index `index_r5000`, the D1 checkpoint (`CKPT`).
**Runtime:** Colab **T4**. Setup ~20 min. Results are written frame by frame to Drive (each frame's lines are closed
straight away, so a disconnect loses nothing); after a disconnect run all cells again and it continues.
Truth is only read in the scoring cells.
""")

md("## 1. Settings")
code("""
DRIVE_DIR = "/content/drive/MyDrive/newdataet1"
CODE_ZIP  = "samf_cfog_code.zip"
MAP_ZIPS  = ["2684532111.zip", "2684532121.zip", "2684532171.zip", "268453231.zip"]   # same order as the index
D1_ZIP    = "d1.zip"
CKPT      = "/content/drive/MyDrive/samf-colab/runs/D1/thermal-uav-paired/best_model.pth"

ALT_MAX   = 1000.0      # frames below this altitude (m)
RADIUS_M  = 5000.0      # search circle around the (moved) start position
OFFSET_M  = 5000.0      # start position moved up to this far from the truth (uniform over the disc)
SEED      = 0           # same moved starts as the hybrid runs
N_TEST    = 20          # first run: 20 frames spread over altitude (the same 20 as the hybrid's check)

INDEX_DIR = f"{DRIVE_DIR}/index_r5000"
RUN_NAME  = f"samfcfog_v3_off{int(OFFSET_M)}_s{SEED}_below{int(ALT_MAX)}"   # v3: v2 + raw altitude (no DEM) + 8.5 s budget
OUT_DIR   = f"{DRIVE_DIR}/results"
WORK, DATA = "/content/samf_cfog", "/content/data"
""")

md("## 2. Drive, GPU, inputs, and is the tile index complete?")
code("""
from google.colab import drive
drive.mount("/content/drive")
import os, subprocess, json
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
need = [f"{DRIVE_DIR}/{f}" for f in [CODE_ZIP, D1_ZIP, *MAP_ZIPS]] + [CKPT, f"{INDEX_DIR}/manifest.json"]
for f in need:
    print(("OK      " if os.path.exists(f) else "MISSING ") + f)
assert all(os.path.exists(f) for f in need), "something is missing"
m = json.load(open(f"{INDEX_DIR}/manifest.json"))
whole = "whole:" + "+".join(z.replace(".zip", "") for z in MAP_ZIPS)
for L in m["sizes"]:
    print(f"  size {L:5d} m: {'whole 4-map area' if whole in m['areas'].get(str(L), []) else 'NOT COMPLETE'}")
assert all(whole in m["areas"].get(str(L), []) for L in m["sizes"]), "the tile index is not complete"
""")

md("## 3. Libraries")
code("""
!pip -q install rasterio pyproj timm==1.0.22 faiss-cpu einops
import torch, rasterio
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| rasterio", rasterio.__version__)
""")

md("## 4. Unzip code, the 4 maps and the frames to Colab's disk")
code("""
import zipfile, glob, time
os.makedirs(DATA, exist_ok=True)
def unzip(src, dst, force=False):
    z = zipfile.ZipFile(src)
    ok = all(os.path.exists(os.path.join(dst, i.filename)) and os.path.getsize(os.path.join(dst, i.filename)) >= i.file_size
             for i in z.infolist() if not i.is_dir())          # >=: overviews make a map bigger
    if ok and not force:
        print("have", os.path.basename(src)); return
    t = time.time(); z.extractall(dst); print(f"unzipped {os.path.basename(src)} in {time.time()-t:.0f} s")
unzip(f"{DRIVE_DIR}/{CODE_ZIP}", "/content", force=True)       # code: always the latest zip
for z in MAP_ZIPS:
    unzip(f"{DRIVE_DIR}/{z}", DATA)
unzip(f"{DRIVE_DIR}/{D1_ZIP}", f"{DATA}/d1")
MAPS = ",".join(f"{DATA}/{z.replace('.zip','')}/BAND.tif" for z in MAP_ZIPS)
IMAGES = f"{DATA}/d1/images"
print("frames:", len(glob.glob(f"{IMAGES}/*.png")))
os.chdir(WORK)
""")

md("## 5. Map overviews (~1.5 min per map, once per session)")
code("""
!python -m prep.overviews {MAPS}
""")

md("## 6. (v3 needs no DEM: height = raw altitude. To compare with the DEM, set use_dem=True in the config and run pipelineB/scripts/fetch_dem.py first.)")

md("## 7. Frames below ALT_MAX, start positions moved up to 5 km, run settings")
code("""
import pandas as pd
meta = pd.read_csv(f"{IMAGES}/metadata.csv")
meta[meta.alt < ALT_MAX].to_csv(f"{WORK}/meta_sel.csv", index=False)
META = f"{WORK}/meta_off{int(OFFSET_M)}_s{SEED}.csv"
!python -m pipeline.make_offset --meta {WORK}/meta_sel.csv --offset-m {OFFSET_M} --seed {SEED} --out {META}
os.makedirs(OUT_DIR, exist_ok=True)
json.dump(dict(samf_ckpt=CKPT, index_dir=INDEX_DIR, radius_m=RADIUS_M, device="cuda", batch=64),
          open(f"{WORK}/run_config.json", "w"), indent=1)
print(open(f"{WORK}/run_config.json").read())
""")

md("""## 8. First: 20 frames spread over altitude (the same 20 as the hybrid's check), then their score
v1 (no whitening) on all 309: ps_accuracy 0.504, answered 69 %, within 1σ 32 %, 1 wrong, check recall 0.65.
v2 adds map-only whitening (learned once from the index, cached as index_r5000/whiten_d1024.npz, ~128 MB), 9 query
copies, neighbour smoothing and CFOG sizes 1.00-1.12. You can skip this cell and run cell 9 directly.""")
code("""
TEST = f"{OUT_DIR}/{RUN_NAME}_n{N_TEST}"
!python -m pipeline.final --images {IMAGES} --meta {META} --map {MAPS} --config {WORK}/run_config.json --out {TEST} --n {N_TEST} 2>&1 | grep -v -i warn
!python -m pipeline.score --run {TEST} --meta {META} --map {MAPS} 2>&1 | grep -v -i warn
""")

md("## 9. All frames below ALT_MAX (resumes after a disconnect)")
code("""
RUN = f"{OUT_DIR}/{RUN_NAME}"
!python -m pipeline.final --images {IMAGES} --meta {META} --map {MAPS} --config {WORK}/run_config.json --out {RUN} 2>&1 | grep -v -i warn
""")

md("## 10. Score (PS points, recall per step, time per step, by altitude)")
code("""
!python -m pipeline.score --run {RUN} --meta {META} --map {MAPS} 2>&1 | grep -v -i warn
""")

md("""
## Reading the scores
- **ps_accuracy**: the problem statement's score (+10 within 1σ … −20 beyond 8σ, 0 for no match) / 10 per frame.
- **answered / wrong_over_8sigma / within_1sigma**: how often it answers, how many answers are badly wrong (−20 each).
- **winner_within_1sigma_if_always_answering**: how good the best place is, even when the rules refused it.
- **recall**: is the true place among the places after the SAMF search (`sq`), the vote (`vote`), the merged list
  that gets checked (`cfog`), and among the checked answers (`fine`)? If `cfog` recall is low, SAMF is the limit;
  if it is high but answers are wrong, the CFOG check or the rules are.
- **seconds_median**: time per step on the T4 (`check` = the CFOG checks). The Jetson is slower; 30 s limit.
- Refusal reasons: `score` (best place too weak), `crop` (its 4 parts disagree), `gap` (a different place almost as good).
""")

nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python"), accelerator="GPU",
                                     colab=dict(provenance=[], gpuType="T4")),
          nbformat=4, nbformat_minor=5)
json.dump(nb, open(NB, "w", encoding="utf-8"), indent=1)
print("written", NB, len(cells), "cells")

skip_dirs = {"dem", "__pycache__", "results", ".pytest_cache"}
skip_files = {"REPORT.md", "NOTION_REPORT.md"}
n = 0
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(ROOT.rglob("*")):
        rel = f.relative_to(ROOT)
        if f.is_dir() or skip_dirs & set(rel.parts) or rel.as_posix() in skip_files or f.suffix in (".pyc", ".tif", ".npz", ".pth"):
            continue
        z.write(f, f"samf_cfog/{rel.as_posix()}")
        n += 1
print("written", ZIP, n, "files", round(ZIP.stat().st_size / 1024), "KB")
