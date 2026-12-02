"""Writes pokaran_d1_configa_colab.ipynb (next to the samf_cfog folder): D1 + Config A (tile scores averaged) with the full pipeline on the
Pokaran frames below 500 m. It builds the Config A tile index for Pokaran (embeddings), learns its whitening, then runs the frozen pipeline once.
Needs desert_full_test_colab.ipynb next to it (its Drive / library cells are reused)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = json.load(open(ROOT.parent / "desert_full_test_colab.ipynb", encoding="utf-8"))["cells"]
NB = ROOT.parent / "pokaran_d1_configa_colab.ipynb"
cells = []
NL = chr(10)


def md(s):
    cells.append(dict(cell_type="markdown", metadata={}, source=s.strip(NL).splitlines(True)))


def code(s):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip(NL).splitlines(True)))


md("""
# D1 + Config A on Pokaran, frames below 500 m: the held-out test (run it once, nothing is tuned here)

Dahisar showed D1 + Config A ahead of D1 (0.825 against 0.699). Config A's own training and epoch choice involved the Dahisar area, so Pokaran is the fair test.
**Everything is frozen** from the Dahisar run: the pipeline, the adaptive K (8 or 50, gap 0.04), 1024-d whitening, `avgraw` fusion, the new preprocessing (Restormer -> MaDCoW -> ortho).
Do not change a setting after looking at the result.

What the notebook does, in order:
1. **Config A tile index for Pokaran** (the embeddings): tiles of 160 / 226 / 320 / 453 / 640 m, in the 5 km circles around the moved starts of the frames below 500 m. Resumable, written to Drive.
2. **Config A whitening**: learned from Config A's own Pokaran map tiles (per tile size), cached next to the index. D1's index and whitening already exist.
3. **Smoke test** (6 frames), then the **full run** on the 178 frames below 500 m, D1 + Config A averaged.
4. **Paired table** against D1 alone with the same preprocessing on the same frames and starts: `results/pokaran_madcow_v1/desert/default`.

The moved starts are the same as every earlier Pokaran run (built for < 1000 m, only the frames < 500 m are run).

**Time (T4):** setup 15-20 min (4 map zips); index build roughly 40-60 min (Config A embeds ~7 ms per tile); whitening a few minutes; the run ~178 frames x ~9 s = ~30 min.
After a disconnect run the cells again; indexes and results continue from Drive. The local disk is wiped on a disconnect, so the setup cell is needed again.

**Needs on Drive (`newdataet1`):** the new `samf_cfog_code.zip` (with the multi-embedder code); `models/configA_ckpt_best.zip`; `restormer_thermal_merged.pth`; the desert files (4 map zips, `d1.zip`, `index_r5000` = the D1 index);
the D1 checkpoint; the reference `results/pokaran_madcow_v1/desert/default`; optionally `dem_pokaran/` (use the same state as in the earlier run).
""")
md("## 1. Settings")
code("""
DRIVE    = "/content/drive/MyDrive/newdataet1"
CODE_ZIP = f"{DRIVE}/samf_cfog_code.zip"
CKPT     = "/content/drive/MyDrive/samf-colab/runs/D1/thermal-uav-paired/best_model.pth"          # D1
CONFIGA_CKPT = f"{DRIVE}/models/configA_ckpt_best.zip"
RESTORMER_W  = f"{DRIVE}/restormer_thermal_merged.pth"
DEM_DRIVE    = f"{DRIVE}/dem_pokaran"                                  # optional, as in the earlier Pokaran run
INDEX_CONFIGA = f"{DRIVE}/index_r5000_configA_lt500"                   # NEW: the Config A index for Pokaran (frames < 500 m)

DATASETS = ["desert"]
ALT_MAX  = 1000.0                     # the moved starts are built for < 1000 m, exactly as in every earlier Pokaran run
RUN_ALT_MAX = 500.0                   # the frames that are run, and the area that is indexed
N_FRAMES = 0                          # 0 = every frame below RUN_ALT_MAX (178)
VARIANTS = "default"
OFFSET_M, SEED, RADIUS_M = 5000.0, 0, 5000.0
RESULTS   = f"{DRIVE}/results/pokaran_d1_configa"
REFERENCE = f"{DRIVE}/results/pokaran_madcow_v1/desert/default"      # D1 alone, new preprocessing, same frames and starts
WORK = "/content/samf_cfog"
EXTRA_CFG = dict(prep_mode="madcow", restormer_ckpt=RESTORMER_W, wallis=True, dem_path="", budget_after_prep=True,
                 configa_ckpt=CONFIGA_CKPT, index_configa=INDEX_CONFIGA)
""")
md("## 2. Drive, GPU")
cells.append(OLD[4])
code("""
need = [CONFIGA_CKPT, RESTORMER_W, f"{DRIVE}/index_r5000/manifest.json", f"{REFERENCE}/predictions.csv", f"{REFERENCE}/candidates.jsonl"]
for f in need:
    print(("OK      " if os.path.exists(f) else "MISSING ") + f)
assert all(os.path.exists(f) for f in need), "something is missing"
tifs = glob.glob(f"{DEM_DRIVE}/*.tif") if os.path.isdir(DEM_DRIVE) else []
if tifs:
    os.makedirs("/content/dem_pokaran", exist_ok=True)
    for f in tifs:
        shutil.copy(f, "/content/dem_pokaran")
    EXTRA_CFG["dem_path"] = "/content/dem_pokaran"
    print("DEM tiles:", [os.path.basename(f) for f in tifs])
else:
    print("no DEM tiles -> the DEM block runs flat")
""")
md("## 3. Libraries, code, helpers")
lib = "".join(OLD[6]["source"])
old = "!pip -q install rasterio pyproj timm==1.0.22 faiss-cpu einops"
assert old in lib
lib = lib.replace(old, old + " peft" + NL + "!pip -q uninstall -y torchao      # Colab's torchao is older than peft needs; peft skips it when it is absent")
old = 'json.dump(dict(samf_ckpt=CKPT, index_dir=c["index"], radius_m=RADIUS_M, device="cuda", batch=64), open(cfg, "w"), indent=1)'
assert old in lib
lib = lib.replace(old, 'json.dump(dict(samf_ckpt=CKPT, index_dir=c["index"], radius_m=RADIUS_M, device="cuda", batch=64, **EXTRA_CFG), open(cfg, "w"), indent=1)')
old2 = '--n {n} --alt-max {ALT_MAX}")'
assert old2 in lib
lib = lib.replace(old2, '--n {n} --alt-max {RUN_ALT_MAX}")')
cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=lib.splitlines(True)))
code("""
import cv2, torch, peft
print("opencv", cv2.__version__, "| torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| peft", peft.__version__)
""")
md("## Pokaran: set up (unzip the 4 maps and the frames, map overviews, moved starts) - ~15-20 min")
code("""
D = setup_dataset("desert")
""")
md("### Config A config, and a check of the model (must print OK)")
code("""
import pandas as pd, numpy as np
base = json.load(open(D["cfg"]))
cfg_ca = dict(base, embedder="configa", input_px=224, configa_ckpt=CONFIGA_CKPT, index_dir=INDEX_CONFIGA)
json.dump(cfg_ca, open(f"{WORK}/cfg_configa_build.json", "w"), indent=1)
sh(f"python -m pipeline.embedders --config {WORK}/cfg_configa_build.json --embedder configa")
# the area to index: the moved starts of the frames below RUN_ALT_MAX only
m = pd.read_csv(D["meta"])
m500 = m[m.alt < RUN_ALT_MAX]
m500.to_csv(f"{WORK}/meta_lt500_desert.csv", index=False)
print(len(m500), "frames below", RUN_ALT_MAX, "m -> the index area")
""")
md("### Build the Config A tile index for Pokaran (resumable; watch the tiles per second)")
code("""
sh(f"python -m pipeline.build_index --map {D['maps']} --meta {WORK}/meta_lt500_desert.csv --config {WORK}/cfg_configa_build.json --max-size 640")
""")
md("### Index check: dim must be 2304; sizes and tile counts, next to the D1 index")
code("""
for name, d in (("d1", f"{DRIVE}/index_r5000"), ("configa", INDEX_CONFIGA)):
    mf = json.load(open(f"{d}/manifest.json"))
    n = {}
    for L in mf["sizes"]:
        n[L] = sum(len(np.load(f)["xy"]) for f in sorted(glob.glob(f"{d}/L{L:g}*.npz")))
    print(name, "dim", mf.get("dim", 8192), "| sizes and tiles:", n)
""")
md("### Learn Config A's whitening for Pokaran (from its own map tiles; cached next to the index). Must print 'whitening learned' / 'whitened to 1024 dims'")
code("""
sh(f'python -c "import json; from pipeline.locate import Index; from pipeline.settings import PipeConfig; '
   f'pc = PipeConfig.load(\\'{WORK}/cfg_configa_build.json\\'); Index(\\'{INDEX_CONFIGA}\\', pc)"')
print(sorted(os.path.basename(f) for f in glob.glob(f"{INDEX_CONFIGA}/whiten*")))
""")
md("### Config of the run: D1 + Config A, avgraw fusion (frozen from the Dahisar run)")
code("""
cfg_run = dict(base, retrieval_models=["d1", "configa"], fusion="avgraw")
json.dump(cfg_run, open(D["cfg"], "w"), indent=1)
print({k: cfg_run[k] for k in ("retrieval_models", "fusion", "index_dir", "index_configa", "prep_mode", "adapt_k") if k in cfg_run})
""")
md("### Smoke test: 6 frames spread over 101-469 m (~5 min: loading the models and indexes). Look for 'error:' reasons and the seconds")
code("""
run_variants(D, 6, f"{RESULTS}/smoke")
p = pd.read_csv(f"{RESULTS}/smoke/default/predictions.csv")
print(p.status.value_counts().to_dict(), "| reasons:", p.reason.fillna("").value_counts().head(4).to_dict())
print("size_m:", p.size_m.tolist(), "| total_s:", p.total_s.round(1).tolist())
""")
md("### Full run: all frames below 500 m, D1 + Config A (resumable)")
code("""
run_variants(D, N_FRAMES, f"{RESULTS}/run")
""")
md("### Tables: D1 + Config A against D1 alone (same preprocessing, same frames and starts)")
code("""
root = f"{RESULTS}/compare"
os.makedirs(root, exist_ok=True)
shutil.copytree(REFERENCE, f"{root}/base", dirs_exist_ok=True)
shutil.copytree(f"{RESULTS}/run/default", f"{root}/d1_configa", dirs_exist_ok=True)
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
From `newdataet1/results/pokaran_d1_configa/compare/`: `comparison.csv` (and `refine_table_d1_configa.csv`), or the output of the last cell.
If the smoke test shows `error:` reasons or the index check shows another dim than 2304, send that output and stop there.
""")
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python"), accelerator="GPU", colab=dict(provenance=[], gpuType="T4")),
          nbformat=4, nbformat_minor=5)
json.dump(nb, open(NB, "w", encoding="utf-8"), indent=1)
print("written", NB, len(cells), "cells")
