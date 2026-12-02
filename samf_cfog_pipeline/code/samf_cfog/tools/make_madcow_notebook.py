"""Writes madcow_dahisar_colab.ipynb (next to the samf_cfog folder): the default pipeline (v3 + adaptive K + refinement) with the NEW
preprocessing (Restormer -> MaDCoW with its map kept -> ortho through the inverse map, Wallis on) on all 500 Dahisar frames.
Needs desert_full_test_colab.ipynb next to it (its Drive / library cells are reused)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = json.load(open(ROOT.parent / "desert_full_test_colab.ipynb", encoding="utf-8"))["cells"]
NB = ROOT.parent / "madcow_dahisar_colab.ipynb"
cells = []
NL = chr(10)


def md(s):
    cells.append(dict(cell_type="markdown", metadata={}, source=s.strip(NL).splitlines(True)))


def code(s):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip(NL).splitlines(True)))


md("""
# New preprocessing on Dahisar: Restormer -> MaDCoW (map kept, Wallis on) -> ortho, then the default pipeline

**One run, V1 only:** all 500 Dahisar frames (100-351 m), the default pipeline (v3 + adaptive K + pose refinement; refinement only acts at >= 300 m)
with the **new preprocessing in place of the old flatten**:

1. **Restormer** on the raw frame (de-vignette, destripe, denoiser; no CLAHE),
2. **MaDCoW-rect** on the robustly normalised restored frame, its warp map **kept in memory** (exact), then **adaptive Wallis**,
3. **ortho through the inverse map** (same ground grid, attitude, camera and height as before; the DEM block gives the height when a DEM tile is set,
   which is not needed here: all frames are < 400 m, where the block uses raw altitude).

Everything after the flatten is unchanged (D1 retrieval, adaptive K, CFOG check, refinement, answer rules).

**Reference for the tables:** the earlier run of the same Dahisar frames (100 frames spread over altitude, v3 + adaptive K, old preprocessing, no
refinement) is copied as `base` for a paired table on those 100 frames. Refinement only changes frames >= 300 m (~18 of those 100), so it is a close reference, not an exact one.

**Time (T4):** setup ~20 min, then ~60-75 min for 500 frames (the new chain adds Restormer + MaDCoW + the ortho; MaDCoW runs on the CPU, its speed on Colab is the
main unknown). The smoke test prints the seconds of every stage.

**Needs on Drive (`newdataet1`):** the new `samf_cfog_code.zip`; **`restormer_thermal_merged.pth`** (from `restormer_deploy.zip`, ~100 MB); the Dahisar folder as before;
the D1 checkpoint; the earlier results `results/ideas_test/dahisar/adaptive` (for the paired table).
""")
md("## 1. Settings")
code("""
DRIVE    = "/content/drive/MyDrive/newdataet1"
CODE_ZIP = f"{DRIVE}/samf_cfog_code.zip"
CKPT     = "/content/drive/MyDrive/samf-colab/runs/D1/thermal-uav-paired/best_model.pth"
RESTORMER_W = f"{DRIVE}/restormer_thermal_merged.pth"      # upload from restormer_deploy.zip

DATASETS = ["dahisar"]
ALT_MAX  = 500.0
N_FRAMES = 0                          # 0 = every frame (500)
VARIANTS = "default"                  # the pipeline as configured: v3 + adaptive K + refinement
WALLIS   = True
EXTRA_CFG = dict(prep_mode="madcow", restormer_ckpt=RESTORMER_W, wallis=WALLIS, dem_path="", budget_after_prep=True)   # budget_after_prep: the 8.5 s check budget starts after the preprocessing
OFFSET_M, SEED, RADIUS_M = 5000.0, 0, 5000.0
RESULTS  = f"{DRIVE}/results/dahisar_madcow_v1"
EARLIER  = f"{DRIVE}/results/ideas_test/dahisar/adaptive"      # v3 + adaptive K, old preprocessing, 100 frames
WORK = "/content/samf_cfog"
""")
md("## 2. Drive, GPU")
cells.append(OLD[4])
code("""
print(("OK      " if os.path.exists(RESTORMER_W) else "MISSING ") + RESTORMER_W)
assert os.path.exists(RESTORMER_W), "upload restormer_thermal_merged.pth (from restormer_deploy.zip) to newdataet1"
""")
md("## 3. Libraries, code, helpers")
lib = "".join(OLD[6]["source"])
old = 'json.dump(dict(samf_ckpt=CKPT, index_dir=c["index"], radius_m=RADIUS_M, device="cuda", batch=64), open(cfg, "w"), indent=1)'
assert old in lib
lib = lib.replace(old, 'json.dump(dict(samf_ckpt=CKPT, index_dir=c["index"], radius_m=RADIUS_M, device="cuda", batch=64, **EXTRA_CFG), open(cfg, "w"), indent=1)')
cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=lib.splitlines(True)))
code("""
import cv2, torch
print("opencv", cv2.__version__, "| torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| cpu cores", os.cpu_count())
print("line segment detector:", hasattr(cv2, "createLineSegmentDetector"))     # MaDCoW's automatic straight lines need it
""")
md("## Dahisar: set up (unzip maps and frames, map overviews, moved starts) - ~20 min")
code("""
D_dahisar = setup_dataset("dahisar")
""")
md("### Check 1: the new ortho coincides with the old flatten (no satellite map needed). Must print PASS")
code("""
sh(f"python -m pipeline.prep_check --images {D_dahisar['images']} --meta {D_dahisar['meta']} --map {D_dahisar['maps']} --config {D_dahisar['cfg']} --n 8")
""")
md("### Smoke test: 6 frames (~3 min). Look for 'error:' reasons, the stage seconds, and the status counts")
code("""
import pandas as pd
run_variants(D_dahisar, 6, f"{RESULTS}/smoke_dahisar")
p = pd.read_csv(f"{RESULTS}/smoke_dahisar/default/predictions.csv")
print(p.status.value_counts().to_dict(), "| reasons:", p.reason.fillna("").value_counts().head(4).to_dict())
T = pd.DataFrame([r for r in (json.loads(l).get("prep_t") for l in open(f"{RESULTS}/smoke_dahisar/default/candidates.jsonl")) if r])
print(T.drop(columns=[c for c in T if T[c].dtype == object]).round(3).to_string())
print("total_s per frame:", p.total_s.round(2).tolist())
""")
md("### Full run: all 500 frames (resumes after a disconnect)")
code("""
run_variants(D_dahisar, N_FRAMES, D_dahisar["out"])
""")
md("### The tables: all 500 frames of the new chain")
code("""
compare(D_dahisar, D_dahisar["out"])
""")
md("### Paired table against the earlier run (v3 + adaptive K, old preprocessing) on the 100 frames both runs share")
code("""
paired = f"{RESULTS}/paired"
os.makedirs(paired, exist_ok=True)
assert os.path.exists(f"{EARLIER}/predictions.csv"), "earlier run missing: " + EARLIER
shutil.copytree(EARLIER, f"{paired}/base", dirs_exist_ok=True)
shutil.copytree(f"{D_dahisar['out']}/default", f"{paired}/default", dirs_exist_ok=True)
compare(D_dahisar, paired)
""")
md("### Stage times of the new chain and the compact summary (copy this back)")
code("""
pd.set_option("display.width", 250, "display.max_columns", 40)
T = pd.DataFrame([r for r in (json.loads(l).get("prep_t") for l in open(f"{D_dahisar['out']}/default/candidates.jsonl")) if r])
T = T.drop(columns=[c for c in T if T[c].dtype == object])
print("seconds per stage (mean / median / p90 / max):")
print(pd.DataFrame(dict(mean=T.mean(), median=T.median(), p90=T.quantile(0.9), max=T.max())).round(3).to_string())
P = pd.read_csv(f"{D_dahisar['out']}/default/predictions.csv")
print(chr(10) + "frames:", len(P), "| status:", P.status.value_counts().to_dict(), "| total_s median %.2f p90 %.2f" % (P.total_s.median(), P.total_s.quantile(0.9)))
print("errors:", int(P.reason.fillna("").str.startswith("error").sum()))
A = pd.read_csv(f"{D_dahisar['out']}/comparison.csv")
cols = ["band", "variant", "frames", "ps_accuracy", "points", "s1_plus10", "s2_plus6", "s4_plus3", "s8_zero", "over8_minus20", "no_match",
        "truth_in_search", "truth_in_places", "median_s", "p90_s"]
print(A[cols].to_string(index=False))
B = pd.read_csv(f"{RESULTS}/paired/comparison.csv")
print(B[cols + ["vs_base", "better", "worse"]].to_string(index=False))
""")
md("""
## What to send back
From `newdataet1/results/dahisar_madcow_v1/`: `dahisar/comparison.csv`, `paired/comparison.csv`, and `dahisar/refine_table_default.csv` if present
(or the output of the last two cells). If Check 1 does not print PASS, send its output instead and stop there.
""")
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python"), accelerator="GPU", colab=dict(provenance=[], gpuType="T4")),
          nbformat=4, nbformat_minor=5)
json.dump(nb, open(NB, "w", encoding="utf-8"), indent=1)
print("written", NB, len(cells), "cells")
