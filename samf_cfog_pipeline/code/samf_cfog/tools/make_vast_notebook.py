"""Writes final_pipeline_check_vast.ipynb from final_pipeline_check_colab.ipynb (run make_derived_notebook.py first): the same run on a vast.ai Jupyter instance.
Differences: no Google Colab drive mount (the needed Drive files are copied once with rclone to /workspace/gdrive, paths follow), the check budget is one
setting (BUDGET_S), the results are zipped at the end for download."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT.parent / "final_pipeline_check_colab.ipynb"
DST = ROOT.parent / "final_pipeline_check_vast.ipynb"
nb = json.load(open(SRC, encoding="utf-8"))
cells = nb["cells"]
NL = chr(10)


def md(s):
    return dict(cell_type="markdown", metadata={}, source=s.strip(NL).splitlines(True))


def code(s):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip(NL).splitlines(True))


src = lambda c: "".join(c["source"])

# ---- settings cell: local paths, budget as a setting
i_set = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and src(c).startswith("DRIVE    ="))
s = src(cells[i_set])
assert '"/content/drive/MyDrive/newdataet1"' in s and "budget=8.5" in s
s = s.replace('DRIVE    = "/content/drive/MyDrive/newdataet1"',
              'GD       = "/workspace/gdrive"                                  # local copy of the Drive files (filled by the next-but-one cell)\n'
              'BUDGET_S = 8.5     # check budget per frame (s), counted in wall-clock time: 8.5 = like the frozen runs (T4). A faster GPU fits more checks in it;\n'
              '                   # raise it (e.g. 30) only for a "best we can" ceiling run and say so when comparing with the baselines\n'
              'DRIVE    = f"{GD}/newdataet1"')
s = s.replace('CKPT     = "/content/drive/MyDrive/samf-colab/', 'CKPT     = f"{GD}/samf-colab/')
s = s.replace("budget=8.5", "budget=BUDGET_S")
assert "/content/drive" not in s, "a Drive path is left in the settings cell"
cells[i_set]["source"] = s.splitlines(True)

# ---- the Colab drive cell -> rclone copy
i_drv = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and "from google.colab import drive" in src(c))
cells[i_drv] = code('''
import os, subprocess, json, glob, time, shutil, zipfile
os.makedirs("/content", exist_ok=True)           # the pipeline code and the unzipped data live under /content (as on Colab)
os.makedirs(GD, exist_ok=True)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
print("free disk (GB):", round(shutil.disk_usage("/content").free / 1e9), "| budget per frame:", BUDGET_S, "s")

# rclone with your Google account: on YOUR PC run   rclone authorize "drive"   (a browser opens), save the token JSON it prints as
# a file rclone_token.json, and upload that file to /workspace here (Jupyter file browser). The token is read from the file, never typed into the notebook.
# It gives access to your Drive: delete the file and the config at the end (last cell).
TOKEN_FILE = "/workspace/rclone_token.json"
CONF = os.path.expanduser("~/.config/rclone/rclone.conf")
if not shutil.which("rclone"):
    subprocess.run("apt-get update -qq && apt-get install -y -qq rclone unzip", shell=True)
assert shutil.which("rclone"), "rclone is missing: install it (https://rclone.org/install/)"
if not os.path.exists(CONF):
    assert os.path.exists(TOKEN_FILE), f"upload your rclone token JSON to {TOKEN_FILE}"
    os.makedirs(os.path.dirname(CONF), exist_ok=True)
    open(CONF, "w").write("[gdrive]\\ntype = drive\\ntoken = " + open(TOKEN_FILE).read().strip() + NL_)

ND = "newdataet1"
FILES = [f"{ND}/samf_cfog_code.zip", f"{ND}/models/configA_ckpt_best.zip", f"{ND}/restormer_thermal_merged.pth",
         "samf-colab/runs/D1/thermal-uav-paired/best_model.pth"]
DIRS = []
if "pokaran" in SITES:
    FILES += [f"{ND}/{z}" for z in ["2684532111.zip", "2684532121.zip", "2684532171.zip", "268453231.zip", "d1.zip"]]
    DIRS += [f"{ND}/index_r5000", f"{ND}/index_r5000_configA_lt500", f"{ND}/results/pokaran_d1_configa/run/default"]
if "dahisar" in SITES:
    FILES += [f"{ND}/dahisar/{z}" for z in ["268234931.zip", "268234921.zip", "d1.zip", "dahisar_meta_off5000_s0.csv"]]
    DIRS += [f"{ND}/dahisar/index_r5000", f"{ND}/dahisar/index_r5000_configA", f"{ND}/results/embedder_full_dahisar_madcow/run_d1_configa/default"]
if "changsha" in SITES:
    DIRS += [f"{ND}/changsha"]

def rc(cmd):
    t = time.time()
    r = subprocess.run(cmd, shell=True)
    print(f"   {r.returncode=} in {time.time() - t:.0f} s")
    return r.returncode

for f in FILES:                                   # one file at a time: a retry after a disconnect only fetches what is missing
    if os.path.exists(f"{GD}/{f}"):
        print("have", f); continue
    print("copy", f); rc(f"rclone copyto gdrive:'{f}' '{GD}/{f}' --transfers 8 --stats 30s")
for d in DIRS:
    print("copy", d); rc(f"rclone copy gdrive:'{d}' '{GD}/{d}' --transfers 8 --stats 30s")
for f in (CODE_ZIP, CKPT):
    print(("OK      " if os.path.exists(f) else "MISSING ") + f)
assert os.path.exists(CODE_ZIP) and os.path.exists(CKPT)
'''.replace("NL_", '"\\n"'))

# ---- intro on top, results zip at the end
intro = md("""
# vast.ai version: Pokaran + Dahisar, `blocks_wide`

This is the Colab notebook of the same name run on a **vast.ai** Jupyter instance (read the text of the next cell for the check itself).

**Rent:** 1 GPU with 24 GB or more (RTX 4090 / A100 40 GB), 8+ CPU cores, 64 GB RAM, **200 GB+ disk**, a PyTorch + CUDA 12 image with Jupyter, fast network. More GPU does not help much (the work is FFT matches; disk and CPU matter).
**Before running:** (1) on your PC run `rclone authorize "drive"`, save the token JSON as `rclone_token.json` and upload it to `/workspace` on the instance; (2) the new `samf_cfog_code.zip` must be on Drive in `newdataet1/`.
**Time budget:** `BUDGET_S` in the settings cell. 8.5 s = the frozen runs; a faster GPU fits more checks in it, so then the timings and possibly the refusals are not comparable with the T4 baselines. Raise it only for a ceiling run and say so.
**Results** are written under `/workspace/gdrive/newdataet1/results/final_pipeline_check`; the last cell zips them for download and removes the rclone token and config.
""")
last = code('''
import shutil, os
z = shutil.make_archive("/workspace/final_pipeline_check_results", "zip", f"{RESULTS}")
print("download:", z, round(os.path.getsize(z) / 1e6, 1), "MB")
# remove the Drive access from this instance
for p in ("/workspace/rclone_token.json", os.path.expanduser("~/.config/rclone/rclone.conf")):
    if os.path.exists(p):
        os.remove(p); print("removed", p)
''')
cells = [intro] + cells + [last]
nb["cells"] = cells
nb["metadata"].pop("accelerator", None)
nb["metadata"].pop("colab", None)
json.dump(nb, open(DST, "w", encoding="utf-8"), indent=1)
txt = json.dumps(nb)
assert "google.colab" not in txt and "/content/drive" not in txt, "a Colab path is left"
print("written", DST, len(cells), "cells")
