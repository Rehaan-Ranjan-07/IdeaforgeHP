"""Writes desert_full_test_colab.ipynb (next to the samf_cfog folder): v3 ("base") vs v3 + idea 5 ("adaptive") on every Pokaran frame below 1000 m."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT.parent / "desert_full_test_colab.ipynb"
cells = []


def md(s):
    cells.append(dict(cell_type="markdown", metadata={}, source=s.strip(chr(10)).splitlines(True)))


def code(s):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip(chr(10)).splitlines(True)))


md("""
# v3 vs v3 + adaptive K, all Pokaran frames below 1000 m (309 frames)

`base` = the v3 pipeline as it is. `adaptive` = v3 + idea 5: search 50 hits, keep only 8 when the best hit leads the second by >= 0.04.
Same frames, same session, paired. Height bands: 0-150, 150-250, 250-350, 350-500, 500-750, 750-1000 m.

**Time (T4):** setup ~15-20 min; then ~30-35 min per variant (309 frames, ~6 s each). Total ~1.5 h. Results are written frame by frame
to Drive; after a disconnect run all cells again and it continues. The smoke test (6 frames spread over 100-1000 m, ~3 min) comes first.

**Needs on Drive:** the current `samf_cfog_code.zip` (replace the old one), `newdataet1` (4 map zips, `d1.zip`, `index_r5000`), the D1 checkpoint.
""")

md("## 1. Settings")
code("""
DRIVE    = "/content/drive/MyDrive/newdataet1"
CODE_ZIP = f"{DRIVE}/samf_cfog_code.zip"
CKPT     = "/content/drive/MyDrive/samf-colab/runs/D1/thermal-uav-paired/best_model.pth"

DATASETS = ["desert"]
ALT_MAX  = 1000.0                     # frames below this altitude (m)
N_FRAMES = 0                          # 0 = every frame below ALT_MAX
VARIANTS = "base,adaptive"
OFFSET_M, SEED, RADIUS_M = 5000.0, 0, 5000.0      # moved starts: the same as every earlier run
RESULTS  = f"{DRIVE}/results/desert_full"
WORK = "/content/samf_cfog"
""")

md("## 2. Drive, GPU")
code("""
from google.colab import drive
drive.mount("/content/drive")
import os, subprocess, json, glob, time, shutil, zipfile
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
for f in (CODE_ZIP, CKPT):
    print(("OK      " if os.path.exists(f) else "MISSING ") + f)
assert os.path.exists(CODE_ZIP) and os.path.exists(CKPT)
""")

md("## 3. Libraries, code, helpers")
code("""
!pip -q install rasterio pyproj timm==1.0.22 faiss-cpu einops
import zipfile
zipfile.ZipFile(CODE_ZIP).extractall("/content")          # always the latest code
os.chdir(WORK)

DS = {
    "dahisar": dict(drive=f"{DRIVE}/dahisar", data="/content/data_dahisar", maps=["268234931.zip", "268234921.zip"],
                    meta_csv="dahisar_meta_off5000_s0.csv", index=f"{DRIVE}/dahisar/index_r5000"),
    "desert":  dict(drive=DRIVE, data="/content/data", maps=["2684532111.zip", "2684532121.zip", "2684532171.zip", "268453231.zip"],
                    meta_csv=None, index=f"{DRIVE}/index_r5000"),
}

def sh(cmd, quiet_warn=True):
    # run a shell command in WORK, print its output as it comes
    p = subprocess.Popen(cmd, shell=True, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        if quiet_warn and "warn" in line.lower():
            continue
        print(line, end="", flush=True)
    p.wait()
    return p.returncode

def unzip(src, dst):
    z = zipfile.ZipFile(src)
    ok = all(os.path.exists(os.path.join(dst, i.filename)) and os.path.getsize(os.path.join(dst, i.filename)) >= i.file_size
             for i in z.infolist() if not i.is_dir())
    if ok:
        print("have", os.path.basename(src)); return
    t = time.time(); z.extractall(dst); print(f"unzipped {os.path.basename(src)} in {time.time()-t:.0f} s")

def setup_dataset(name):
    c = DS[name]
    need = [f"{c['drive']}/{z}" for z in c["maps"] + ["d1.zip"]] + [f"{c['index']}/manifest.json"]
    if c["meta_csv"]:
        need.append(f"{c['drive']}/{c['meta_csv']}")
    for f in need:
        print(("OK      " if os.path.exists(f) else "MISSING ") + f)
    assert all(os.path.exists(f) for f in need), "something is missing"
    free = shutil.disk_usage("/content").free / 1e9
    print(f"free disk: {free:.0f} GB")
    os.makedirs(c["data"], exist_ok=True)
    for z in c["maps"]:
        unzip(f"{c['drive']}/{z}", c["data"])
    unzip(f"{c['drive']}/d1.zip", f"{c['data']}/d1")
    maps = ",".join(f"{c['data']}/{z.replace('.zip', '')}/BAND.tif" for z in c["maps"])
    images = f"{c['data']}/d1/images"
    sh(f"python -m prep.overviews {maps}")
    import pandas as pd
    meta = f"{WORK}/meta_{name}.csv"
    if c["meta_csv"]:
        shutil.copy(f"{c['drive']}/{c['meta_csv']}", meta)
    else:
        m = pd.read_csv(f"{images}/metadata.csv")
        m[m.alt < ALT_MAX].to_csv(f"{WORK}/meta_sel_{name}.csv", index=False)
        sh(f"python -m pipeline.make_offset --meta {WORK}/meta_sel_{name}.csv --offset-m {OFFSET_M} --seed {SEED} --out {meta}")
    cfg = f"{WORK}/cfg_{name}.json"
    json.dump(dict(samf_ckpt=CKPT, index_dir=c["index"], radius_m=RADIUS_M, device="cuda", batch=64), open(cfg, "w"), indent=1)
    d = pd.read_csv(meta)
    d = d[d.alt < ALT_MAX]
    print(f"{name}: {len(d)} frames below {ALT_MAX:g} m (altitude {d.alt.min():.0f}-{d.alt.max():.0f} m)")
    return dict(name=name, maps=maps, images=images, meta=meta, cfg=cfg, out=f"{RESULTS}/{name}")

def run_variants(D, n, out):
    sh(f"python -m pipeline.variants --images {D['images']} --meta {D['meta']} --map {D['maps']} --config {D['cfg']} "
       f"--out-root {out} --variants {VARIANTS} --n {n} --alt-max {ALT_MAX}")

def compare(D, out):
    sh(f"python -m pipeline.compare --root {out} --meta {D['meta']} --map {D['maps']} --name {D['name']}")
""")


md("## Desert (Pokaran, 100-1000 m)")
md("### Set up (unzip maps and frames, map overviews, moved starts) - ~15-20 min")
code("""
D_desert = setup_dataset("desert")
""")
md("### Smoke test: 6 frames spread over the heights, both variants (~3 min). Look for 'error:' in the reason column.")
code("""
run_variants(D_desert, 6, f"{RESULTS}/smoke_desert")
compare(D_desert, f"{RESULTS}/smoke_desert")
""")
md("### Full run: all frames, base then adaptive (resumes after a disconnect)")
code("""
run_variants(D_desert, N_FRAMES, D_desert["out"])
""")
md("### The tables")
code("""
compare(D_desert, D_desert["out"])
""")
md("### Compact before / after table (copy this one back)")
code("""
import pandas as pd
pd.set_option("display.width", 250, "display.max_columns", 40)
A = pd.read_csv(f"{RESULTS}/desert/comparison.csv")
cols = ["band", "variant", "frames", "ps_accuracy", "vs_base", "better", "worse", "s1_plus10", "s2_plus6", "s4_plus3",
        "s8_zero", "over8_minus20", "no_match", "truth_in_search", "truth_in_places", "median_s", "p90_s"]
print(A[cols].to_string(index=False))
""")
md("""
## What to send back
`desert/comparison.csv` and `desert/adaptive_gap_table.csv` from `newdataet1/results/desert_full/` on Drive (or the output of the two
table cells).
""")

nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python"), accelerator="GPU", colab=dict(provenance=[], gpuType="T4")),
          nbformat=4, nbformat_minor=5)
json.dump(nb, open(NB, "w", encoding="utf-8"), indent=1)
print("written", NB, len(cells), "cells")
