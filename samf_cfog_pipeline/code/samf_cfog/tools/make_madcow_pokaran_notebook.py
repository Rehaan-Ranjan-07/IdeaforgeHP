"""Writes madcow_pokaran_colab.ipynb (next to the samf_cfog folder): the default pipeline (v3 + adaptive K + refinement) with the NEW
preprocessing (Restormer -> MaDCoW with its map kept, Wallis on -> ortho, DEM block heights when DEM tiles are on Drive) on the Pokaran
frames below 500 m. The same moved starts as every earlier Pokaran run (the meta is built for < 1000 m, only the frames < 500 m are run).
Needs desert_full_test_colab.ipynb next to it (its Drive / library cells are reused)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = json.load(open(ROOT.parent / "desert_full_test_colab.ipynb", encoding="utf-8"))["cells"]
NB = ROOT.parent / "madcow_pokaran_colab.ipynb"
cells = []
NL = chr(10)


def md(s):
    cells.append(dict(cell_type="markdown", metadata={}, source=s.strip(NL).splitlines(True)))


def code(s):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip(NL).splitlines(True)))


md("""
# New preprocessing on Pokaran, frames below 500 m: Restormer -> MaDCoW (map kept, Wallis on) -> ortho (+ DEM block), then the default pipeline

**One run:** the 178 Pokaran frames below 500 m (101-469 m), the default pipeline (v3 + adaptive K + pose refinement, active from 300 m) with the
**new preprocessing in place of the old flatten**:

1. **Restormer** on the raw frame (de-vignette, destripe, denoiser; no CLAHE),
2. **MaDCoW-rect** on the robustly normalised restored frame, warp map **kept in memory**, then **adaptive Wallis**,
3. **ortho through the inverse map**, with the **DEM block** deciding the height (raw altitude below 400 m, DEM fading in from 400 m; terrain-aware ortho only where
   the terrain is real). Optional: it needs the two Copernicus tiles on Drive (`newdataet1/dem_pokaran/`); without them the block runs flat.

**Exact reference:** the earlier Pokaran run of the **same pipeline with the old preprocessing** (`results/desert_refine/desert/refine`: v3 + adaptive K + refinement,
309 frames < 1000 m, the same moved starts). The paired table compares the two on the same frames: the only difference is the preprocessing.

**Time (T4):** setup ~15-20 min (4 map zips), then ~25-35 min for 178 frames (about 8-10 s per frame: the new chain adds ~2 s). The check budget starts after the
preprocessing, as in the Dahisar run.

**Needs on Drive (`newdataet1`):** the new `samf_cfog_code.zip`; `restormer_thermal_merged.pth`; the desert files as before (4 map zips, `d1.zip`, `index_r5000`); the D1
checkpoint; `results/desert_refine/desert/refine` (the reference); optionally `dem_pokaran/` with `Copernicus_DSM_COG_10_N26_00_E071_00_DEM.tif` and `..._N27_00_E071_00_DEM.tif`.
""")
md("## 1. Settings")
code("""
DRIVE    = "/content/drive/MyDrive/newdataet1"
CODE_ZIP = f"{DRIVE}/samf_cfog_code.zip"
CKPT     = "/content/drive/MyDrive/samf-colab/runs/D1/thermal-uav-paired/best_model.pth"
RESTORMER_W = f"{DRIVE}/restormer_thermal_merged.pth"
DEM_DRIVE   = f"{DRIVE}/dem_pokaran"                         # optional: the two Copernicus tiles (N26 and N27, E071)

DATASETS = ["desert"]
ALT_MAX  = 1000.0                     # the moved starts are built for < 1000 m, exactly as in every earlier Pokaran run
RUN_ALT_MAX = 500.0                   # the frames that are run
N_FRAMES = 0                          # 0 = every frame below RUN_ALT_MAX (178)
VARIANTS = "default"                  # the pipeline as configured: v3 + adaptive K + refinement
WALLIS   = True
EXTRA_CFG = dict(prep_mode="madcow", restormer_ckpt=RESTORMER_W, wallis=WALLIS, dem_path="", budget_after_prep=True)
OFFSET_M, SEED, RADIUS_M = 5000.0, 0, 5000.0
RESULTS  = f"{DRIVE}/results/pokaran_madcow_v1"
REFERENCE = f"{DRIVE}/results/desert_refine/desert/refine"     # same pipeline, old preprocessing, 309 frames < 1000 m
WORK = "/content/samf_cfog"
""")
md("## 2. Drive, GPU")
cells.append(OLD[4])
code("""
print(("OK      " if os.path.exists(RESTORMER_W) else "MISSING ") + RESTORMER_W)
assert os.path.exists(RESTORMER_W), "upload restormer_thermal_merged.pth (from restormer_deploy.zip) to newdataet1"
print(("OK      " if os.path.exists(f"{REFERENCE}/predictions.csv") else "MISSING ") + REFERENCE)
tifs = glob.glob(f"{DEM_DRIVE}/*.tif") if os.path.isdir(DEM_DRIVE) else []
if tifs:
    os.makedirs("/content/dem_pokaran", exist_ok=True)
    for f in tifs:
        shutil.copy(f, "/content/dem_pokaran")
    EXTRA_CFG["dem_path"] = "/content/dem_pokaran"
    print("DEM tiles:", [os.path.basename(f) for f in tifs])
else:
    print("no DEM tiles in", DEM_DRIVE, "-> the DEM block runs flat (raw altitude), identical to the old height below 400 m")
""")
md("## 3. Libraries, code, helpers")
lib = "".join(OLD[6]["source"])
old = 'json.dump(dict(samf_ckpt=CKPT, index_dir=c["index"], radius_m=RADIUS_M, device="cuda", batch=64), open(cfg, "w"), indent=1)'
assert old in lib
lib = lib.replace(old, 'json.dump(dict(samf_ckpt=CKPT, index_dir=c["index"], radius_m=RADIUS_M, device="cuda", batch=64, **EXTRA_CFG), open(cfg, "w"), indent=1)')
old2 = '--n {n} --alt-max {ALT_MAX}")'
assert old2 in lib
lib = lib.replace(old2, '--n {n} --alt-max {RUN_ALT_MAX}")')
cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=lib.splitlines(True)))
code("""
import cv2, torch
print("opencv", cv2.__version__, "| torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| cpu cores", os.cpu_count())
print("line segment detector:", hasattr(cv2, "createLineSegmentDetector"))     # MaDCoW's automatic straight lines need it
""")
md("## Pokaran: set up (unzip the 4 maps and the frames, map overviews, moved starts) - ~15-20 min")
code("""
D_desert = setup_dataset("desert")
""")
md("### Check 1: the new ortho coincides with the old flatten (frames < 500 m, MaDCoW map only; no satellite map needed). Must print PASS")
code("""
sh(f"python -m pipeline.prep_check --images {D_desert['images']} --meta {D_desert['meta']} --map {D_desert['maps']} --config {D_desert['cfg']} --n 8 --alt-max {RUN_ALT_MAX}")
""")
md("### Smoke test: 6 frames spread over 101-469 m (~3 min). Look for 'error:' reasons, the stage seconds and the DEM modes")
code("""
import pandas as pd
run_variants(D_desert, 6, f"{RESULTS}/smoke_desert")
p = pd.read_csv(f"{RESULTS}/smoke_desert/default/predictions.csv")
print(p.status.value_counts().to_dict(), "| reasons:", p.reason.fillna("").value_counts().head(4).to_dict())
PT = [json.loads(l).get("prep_t") or {} for l in open(f"{RESULTS}/smoke_desert/default/candidates.jsonl")]
T = pd.DataFrame(PT)
print(T.drop(columns=[c for c in T if T[c].dtype == object]).round(3).to_string())
print("DEM modes:", T["dem_mode"].value_counts(dropna=False).to_dict() if "dem_mode" in T else "no DEM block (flat)")
print("size_m:", p.size_m.tolist(), "| total_s per frame:", p.total_s.round(2).tolist())
""")
md("### Full run: all frames below 500 m (resumes after a disconnect)")
code("""
run_variants(D_desert, N_FRAMES, D_desert["out"])
""")
md("### The tables: the new chain on the Pokaran frames < 500 m")
code("""
compare(D_desert, D_desert["out"])
""")
md("### Paired table against the same pipeline with the old preprocessing (same frames, same starts)")
code("""
paired = f"{RESULTS}/paired"
os.makedirs(paired, exist_ok=True)
assert os.path.exists(f"{REFERENCE}/predictions.csv"), "reference run missing: " + REFERENCE
shutil.copytree(REFERENCE, f"{paired}/base", dirs_exist_ok=True)
shutil.copytree(f"{D_desert['out']}/default", f"{paired}/default", dirs_exist_ok=True)
compare(D_desert, paired)
""")
md("### Stage times of the new chain and the compact summary (copy this back)")
code("""
pd.set_option("display.width", 250, "display.max_columns", 40)
T = pd.DataFrame([json.loads(l).get("prep_t") or {} for l in open(f"{D_desert['out']}/default/candidates.jsonl")])
modes = T["dem_mode"].value_counts(dropna=False).to_dict() if "dem_mode" in T else "no DEM block"
T = T.drop(columns=[c for c in T if T[c].dtype == object])
print("seconds per stage (mean / median / p90 / max):")
print(pd.DataFrame(dict(mean=T.mean(), median=T.median(), p90=T.quantile(0.9), max=T.max())).round(3).to_string())
print("DEM modes:", modes)
P = pd.read_csv(f"{D_desert['out']}/default/predictions.csv")
print(chr(10) + "frames:", len(P), "| status:", P.status.value_counts().to_dict(), "| total_s median %.2f p90 %.2f" % (P.total_s.median(), P.total_s.quantile(0.9)))
print("errors:", int(P.reason.fillna("").str.startswith("error").sum()))
A = pd.read_csv(f"{D_desert['out']}/comparison.csv")
cols = ["band", "variant", "frames", "ps_accuracy", "points", "s1_plus10", "s2_plus6", "s4_plus3", "s8_zero", "over8_minus20", "no_match",
        "truth_in_search", "truth_in_places", "median_s", "p90_s"]
print(A[cols].to_string(index=False))
B = pd.read_csv(f"{RESULTS}/paired/comparison.csv")
print(B[cols + ["vs_base", "better", "worse"]].to_string(index=False))
""")
md("""
## What to send back
From `newdataet1/results/pokaran_madcow_v1/`: `desert/comparison.csv`, `paired/comparison.csv`, `desert/refine_table_default.csv` if present
(or the output of the last cell). If Check 1 does not print PASS, send its output instead and stop there.
""")
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python"), accelerator="GPU", colab=dict(provenance=[], gpuType="T4")),
          nbformat=4, nbformat_minor=5)
json.dump(nb, open(NB, "w", encoding="utf-8"), indent=1)
print("written", NB, len(cells), "cells")
