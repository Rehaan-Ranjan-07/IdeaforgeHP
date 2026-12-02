"""Writes changsha_d1_configa_colab.ipynb (next to the samf_cfog folder): the frozen D1 + Config A pipeline on 500 frames of the SCC-Loc Thermal-UAV
test split (Changsha): tiles -> embeddings (both models) -> whitening -> the full pipeline run. Part 1 needs only the map and the metadata JSON
(so it can run while the frames are still uploading); part 2 needs the frames.
Needs desert_full_test_colab.ipynb next to it (its Drive / library cells are reused)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = json.load(open(ROOT.parent / "desert_full_test_colab.ipynb", encoding="utf-8"))["cells"]
NB = ROOT.parent / "changsha_d1_configa_colab.ipynb"
cells = []
NL = chr(10)


def md(s):
    cells.append(dict(cell_type="markdown", metadata={}, source=s.strip(NL).splitlines(True)))


def code(s):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip(NL).splitlines(True)))


md("""
# D1 + Config A on Changsha (SCC-Loc Thermal-UAV, test split): a third area, run once, nothing tuned

500 frames of the test split (125 from each of 4 flights: city day / night, village day / night; 205-329 m above ground, 1280 x 1024), the **frozen** pipeline from the Dahisar and Pokaran runs:
D1 + Config A tile scores averaged (avgraw), whitening 1024-d, adaptive K (8 or 50, gap 0.04), vote, cheap CFOG order, whole-frame CFOG check (8.5 s budget), answer rules, refinement (>= 300 m).
Starts are moved up to 5 km from the truth (seed 0), as in every earlier test. **Do not change a setting after looking at the result.**

**Part 1 (no frames needed, can run while the frames upload):** the grey map (the reference map is RGB, our reader takes one band), the metadata and the moved starts, the tile index of both models, the whitening of both.
**Part 2 (needs the frames in `newdataet1/changsha/test_frames`):** smoke test, the 500-frame run, the tables.

**Time budget:** the frozen runs stopped checking new places after 8.5 s per frame (a Jetson limit). Here accuracy matters and latency does not, so `TIME_BUDGET = 60` s; this is the only setting that differs from the frozen Dahisar / Pokaran runs
(early stop still ends confident frames early; on Dahisar about 21 % of the remaining no-matches were time-outs). Set it to 8.5 for a like-for-like latency run.

**Frame size:** the 1280 x 1024 frames are shrunk 4x to 320 x 256 (`SCALE = 0.25`, area average, intrinsics scaled: fx = 500 px) - the size of the sensor this pipeline was built for. At full size one frame took ~21 s and the
8.5 s check budget was gone after one check (all no match). The ground footprint is the same, so the 160 m tile still applies; the indexes and whitenings of part 1 do not depend on the frame size.

How the data is mapped to our inputs (`pipeline/convert_changsha.py`): truth = the frame's lat / lon (camera straight down); height = the laser rangefinder `rel_height`; attitude: pitch 0, roll 0, yaw = gimbal yaw + 180 deg
(checked on 12 frames against the map: of 8 yaw conventions this one scored best on 9 of 12); camera: pinhole, fx = fy = 2001 px at 1280 x 1024 (12 mm lens, 9.83 mm sensor diagonal), 500 px at the shrunk 320 x 256; no distortion.
Scoring: the same problem-statement points; sigma = sqrt(8^2 + (3 x gsd)^2) is about 8 m here, so "<= 1 sigma" means within about 8 m.

**Preprocessing (`PREP`):** `"madcow"` (Restormer -> MaDCoW -> ortho) is the chain the frozen Dahisar and Pokaran results used, so it is the main run. The chain was made for our 320 x 256 16-bit frames; here the frames are 1280 x 1024 8-bit, so
watch the seconds per frame and any `error:` reasons in the smoke test (Restormer on a frame this large may be slow or run out of GPU memory). The indexes and the whitening do not depend on `PREP`, so a second run with `PREP = "current"`
(plain ortho + stretch) only needs the settings cell, the config cell and part 2 run again; results go to `results_<PREP>`.

**Index size:** the frames are at 0.15 m/px, so the 160 m tile is the one that fits (226 m is built as a spare): about 25k + 13k tiles over the whole map, a few minutes per model.
**Time (T4):** part 1 about 25-35 min (map copy + grey conversion ~10 min, two indexes ~6 min each, whitening ~3 min); part 2: 500 frames x ~7-9 s = ~1-1.3 h, resumable.

**Needs on Drive (`newdataet1`):** the new `samf_cfog_code.zip`; the D1 checkpoint; `models/configA_ckpt_best.zip`; `changsha/ref.tif`, `changsha/test_Thermal_sample500.json`, and for part 2 `changsha/test_frames/` (500 JPG).
""")
md("## 1. Settings")
code("""
DRIVE    = "/content/drive/MyDrive/newdataet1"
CODE_ZIP = f"{DRIVE}/samf_cfog_code.zip"
CKPT     = "/content/drive/MyDrive/samf-colab/runs/D1/thermal-uav-paired/best_model.pth"          # D1
CONFIGA_CKPT = f"{DRIVE}/models/configA_ckpt_best.zip"
RESTORMER_W  = f"{DRIVE}/restormer_thermal_merged.pth"                  # only for PREP = "madcow"

CH           = f"{DRIVE}/changsha"
REF_RGB      = f"{CH}/ref.tif"                                          # the reference map (RGB, EPSG:32649, 0.3 m/px)
BAND_DRIVE   = f"{CH}/BAND_gray.tif"                                    # the grey copy with overviews (made once, kept on Drive)
JSON_SAMPLE  = f"{CH}/test_Thermal_sample500.json"                      # metadata of the 500 frames
FRAMES_DRIVE = f"{CH}/test_frames"                                      # the 500 JPG (part 2)
INDEX_D1     = f"{CH}/index_d1"
INDEX_CONFIGA = f"{CH}/index_configA"

PREP = "madcow"         # "madcow": Restormer -> MaDCoW -> ortho = the preprocessing of the frozen Dahisar / Pokaran runs (the main run)   |   "current": plain ortho + 1-99 % stretch (a second run, to see whether the chain matters on this sensor)
OFFSET_M, SEED, RADIUS_M = 5000.0, 0, 5000.0
ALT_MAX = 1000.0
TIME_BUDGET = 60.0      # seconds after which no new place is checked. The frozen runs used 8.5 s (a Jetson limit); latency is not the goal here, accuracy is, so it is raised. Early stop still ends confident frames early
SCALE = 0.25            # frames are shrunk 4x to 320 x 256 (the sensor size the pipeline was built for; at 1280 x 1024 one frame takes ~21 s and the check budget is gone after one check)
MAX_SIZE = 226          # tile sizes built: 160 and 226 m (the frames use 160 m)
RUN_D1_ALONE = False    # True: also run D1 alone on the same frames (one more ~1 h run) for a paired comparison
RESULTS = f"{CH}/results_{PREP}"
LOC  = "/content/changsha"
WORK = "/content/samf_cfog"
EXTRA_CFG = dict(prep_mode="madcow", restormer_ckpt=RESTORMER_W, wallis=True, dem_path="", budget_after_prep=True) if PREP == "madcow" else {}
EXTRA_CFG["time_budget_s"] = TIME_BUDGET
""")
md("## 2. Drive, GPU")
cells.append(OLD[4])
code("""
need = [CONFIGA_CKPT, REF_RGB if not os.path.exists(BAND_DRIVE) else BAND_DRIVE, JSON_SAMPLE]
if PREP == "madcow":
    need.append(RESTORMER_W)
for f in need:
    print(("OK      " if os.path.exists(f) else "MISSING ") + f)
assert all(os.path.exists(f) for f in need), "something is missing"
""")
md("## 3. Libraries, code, helpers")
lib = "".join(OLD[6]["source"])
old = "!pip -q install rasterio pyproj timm==1.0.22 faiss-cpu einops"
assert old in lib
lib = lib.replace(old, old + " peft" + NL + "!pip -q uninstall -y torchao      # Colab's torchao is older than peft needs; peft skips it when it is absent")
cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=lib.splitlines(True)))
code("""
import cv2, torch, peft
import pandas as pd, numpy as np
print("opencv", cv2.__version__, "| torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| peft", peft.__version__)
""")
md("## PART 1 (no frames needed)")
md("### The map: grey GeoTIFF with overviews (the first time: copy ref.tif, convert, overviews, keep a copy on Drive; ~10 min; later sessions copy the grey one)")
code("""
os.makedirs(LOC, exist_ok=True)
BAND = f"{LOC}/BAND.tif"
if not os.path.exists(BAND):
    t = time.time()
    if os.path.exists(BAND_DRIVE):
        shutil.copy(BAND_DRIVE, BAND)
        print(f"copied the grey map from Drive in {time.time() - t:.0f} s")
        sh(f"python -m prep.overviews {BAND}")                      # prints 'already there'
    else:
        shutil.copy(REF_RGB, f"{LOC}/ref.tif")
        print(f"copied ref.tif in {time.time() - t:.0f} s; converting to one grey band ...")
        assert sh(f"python -m pipeline.convert_changsha map --src {LOC}/ref.tif --dst {BAND}") == 0
        os.remove(f"{LOC}/ref.tif")
        sh(f"python -m prep.overviews {BAND}")
        shutil.copy(BAND, BAND_DRIVE)
        print("grey map with overviews saved to", BAND_DRIVE)
import rasterio
with rasterio.open(BAND) as s:
    print("map:", s.crs, s.res, s.width, "x", s.height, "bands", s.count, "overviews", s.overviews(1), f"| {os.path.getsize(BAND) / 1e9:.2f} GB")
""")
md("### The metadata in our layout, and the moved starts (up to 5 km, seed 0)")
code("""
META0, META = f"{WORK}/changsha_meta0.csv", f"{WORK}/changsha_meta_moved.csv"
assert sh(f"python -m pipeline.convert_changsha meta --json {JSON_SAMPLE} --scale {SCALE} --out {META0}") == 0
assert sh(f"python -m pipeline.make_offset --meta {META0} --offset-m {OFFSET_M} --seed {SEED} --out {META}") == 0
m = pd.read_csv(META)
print(m.groupby("flight").agg(frames=("filename", "size"), alt_min=("alt", "min"), alt_max=("alt", "max")).round(0).to_string())
""")
md("### Configs: one per model for building its index, and the run config (D1 + Config A)")
code("""
base = dict(samf_ckpt=CKPT, radius_m=RADIUS_M, device="cuda", batch=64, **EXTRA_CFG)
cfg_d1_build = dict(base, embedder="d1", input_px=252, index_dir=INDEX_D1)
cfg_ca_build = dict(base, embedder="configa", input_px=224, configa_ckpt=CONFIGA_CKPT, index_dir=INDEX_CONFIGA)
cfg_run = dict(base, index_dir=INDEX_D1, index_configa=INDEX_CONFIGA, configa_ckpt=CONFIGA_CKPT, retrieval_models=["d1", "configa"], fusion="avgraw")
for name, c in (("d1_build", cfg_d1_build), ("configa_build", cfg_ca_build), ("run_d1_configa", cfg_run), ("run_d1", dict(base, index_dir=INDEX_D1))):
    json.dump(c, open(f"{WORK}/cfg_{name}.json", "w"), indent=1)
sh(f"python -m pipeline.embedders --config {WORK}/cfg_d1_build.json --embedder d1")
sh(f"python -m pipeline.embedders --config {WORK}/cfg_configa_build.json --embedder configa")
""")
md("### Tiles and embeddings, D1 (resumable; ~25-40 tiles per second means a few minutes)")
code("""
sh(f"python -m pipeline.build_index --map {BAND} --meta {META} --config {WORK}/cfg_d1_build.json --max-size {MAX_SIZE}")
""")
md("### Tiles and embeddings, Config A (resumable)")
code("""
sh(f"python -m pipeline.build_index --map {BAND} --meta {META} --config {WORK}/cfg_configa_build.json --max-size {MAX_SIZE}")
""")
md("### Index check: dim 8192 and 2304, the same tiles per size in both")
code("""
for name, d in (("d1", INDEX_D1), ("configa", INDEX_CONFIGA)):
    mf = json.load(open(f"{d}/manifest.json"))
    n = {}
    for L in mf["sizes"]:
        n[L] = sum(len(np.load(f)["xy"]) for f in sorted(glob.glob(f"{d}/L{L:g}*.npz")))
    print(name, "dim", mf.get("dim", 8192), "| sizes and tiles:", n)
""")
md("### Whitening of both models, learned from their own Changsha map tiles (cached next to each index). Must print 'whitened to 1024 dims' twice")
code("""
for name, c in (("d1", "cfg_d1_build"), ("configa", "cfg_configa_build")):
    sh(f'python -c "from pipeline.locate import Index; from pipeline.settings import PipeConfig; '
       f'pc = PipeConfig.load(\\'{WORK}/{c}.json\\'); Index(pc.index_dir, pc)"')
print({n: sorted(os.path.basename(f) for f in glob.glob(f"{d}/whiten*")) for n, d in (("d1", INDEX_D1), ("configa", INDEX_CONFIGA))})
""")
md("## PART 2 (needs the frames: `newdataet1/changsha/test_frames`, 500 JPG)")
md("### Copy the frames to the local disk and check they match the metadata")
code("""
FR_RAW, FR = f"{LOC}/frames_raw", f"{LOC}/frames"
os.makedirs(FR_RAW, exist_ok=True)
t = time.time()
names = os.listdir(FRAMES_DRIVE)
for fn in names:
    if not os.path.exists(f"{FR_RAW}/{fn}"):
        shutil.copy(f"{FRAMES_DRIVE}/{fn}", f"{FR_RAW}/{fn}")
print(f"{len(names)} frames in Drive folder, copied in {time.time() - t:.0f} s")
assert sh(f"python -m pipeline.convert_changsha frames --src {FR_RAW} --dst {FR} --scale {SCALE}") == 0
m = pd.read_csv(META)
missing = [f for f in m.filename if not os.path.exists(f"{FR}/{f}")]
print("metadata rows:", len(m), "| frames missing:", len(missing))
assert not missing, "upload is not finished: " + str(missing[:3])
img = cv2.imread(f"{FR}/{m.filename.iloc[0]}", cv2.IMREAD_UNCHANGED)
print("first frame:", img.shape, img.dtype)
D = dict(name="changsha", maps=BAND, images=FR, meta=META, cfg=f"{WORK}/cfg_run_d1_configa.json", out=RESULTS)
""")
md("### Configs of the runs and a helper that runs one of them")
code("""
def run_cfg(name, n, out):
    sh(f"python -m pipeline.variants --images {D['images']} --meta {D['meta']} --map {D['maps']} --config {WORK}/cfg_{name}.json "
       f"--out-root {out} --variants default --n {n} --alt-max {ALT_MAX}")
""")
md("### Smoke test: 6 frames (~4 min with loading the models and indexes). Look for 'error:' reasons, the status counts, size_m (expect 160) and the seconds")
code("""
run_cfg("run_d1_configa", 6, f"{RESULTS}/smoke")
p = pd.read_csv(f"{RESULTS}/smoke/default/predictions.csv")
print(p.status.value_counts().to_dict(), "| reasons:", p.reason.fillna("").value_counts().head(4).to_dict())
print("size_m:", p.size_m.tolist(), "| valid_frac:", p.valid_frac.round(2).tolist(), "| total_s:", p.total_s.round(1).tolist())
compare(D, f"{RESULTS}/smoke")
""")
md("### Full run: 500 frames, D1 + Config A (resumable)")
code("""
run_cfg("run_d1_configa", 0, f"{RESULTS}/run_d1_configa")
""")
md("### Optional: D1 alone on the same frames (only when RUN_D1_ALONE = True)")
code("""
if RUN_D1_ALONE:
    run_cfg("run_d1", 0, f"{RESULTS}/run_d1")
else:
    print("skipped")
""")
md("### The tables (by height band; with D1 alone as `base` when it was run)")
code("""
root = f"{RESULTS}/compare"
os.makedirs(root, exist_ok=True)
shutil.copytree(f"{RESULTS}/run_d1_configa/default", f"{root}/default", dirs_exist_ok=True)
if RUN_D1_ALONE:
    shutil.copytree(f"{RESULTS}/run_d1/default", f"{root}/base", dirs_exist_ok=True)
compare(D, root)
""")
md("### Per flight (city / village, day / night) and the error of the answered frames (copy this back)")
code("""
import sys
sys.path.insert(0, WORK)
from prep.config import PrepConfig, b_import
from prep.tiles import SatMap, to_map_xy
b_import(PrepConfig())
from ppt.scoring import ps_points, ps_sigma
from pipeline.compare import load_run
smap = SatMap(BAND.split(","))
meta = pd.read_csv(META)
d = load_run(f"{root}/default", meta, smap, to_map_xy, ps_sigma, ps_points).merge(meta[["filename", "flight", "daynight"]], on="filename")
pd.set_option("display.width", 250, "display.max_columns", 40)
def summ(g):
    a = g[g.status == "ok"]
    return pd.Series(dict(frames=len(g), ps_accuracy=round(g.points.sum() / (10.0 * len(g)), 3), no_match=int((g.status != "ok").sum()),
                          within_1sigma=int((a.err_m <= a.sigma).sum()), over_8sigma=int((a.err_m > 8 * a.sigma).sum()),
                          median_err_m=round(float(a.err_m.median()), 1) if len(a) else np.nan, p90_err_m=round(float(a.err_m.quantile(0.9)), 1) if len(a) else np.nan,
                          truth_in_search=round(float(g.in_sq.mean()), 3), truth_in_places=round(float(g.in_cfog.mean()), 3),
                          median_s=round(float(g.total_s.median()), 2), p90_s=round(float(g.total_s.quantile(0.9)), 2)))
print(d.groupby("flight").apply(summ).to_string())
print(d.groupby("daynight").apply(summ).to_string())
print(summ(d).to_frame("all").T.to_string())
d.to_csv(f"{root}/per_frame.csv", index=False)
""")
md("""
## What to send back
From `newdataet1/changsha/results_<PREP>/compare/`: `comparison.csv`, `per_frame.csv`, and the output of the last cell.
If the smoke test shows `error:` reasons, a size_m other than 160, or all frames with no match, send that output and stop there (the yaw convention or the map are the first suspects).
""")
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python"), accelerator="GPU", colab=dict(provenance=[], gpuType="T4")),
          nbformat=4, nbformat_minor=5)
json.dump(nb, open(NB, "w", encoding="utf-8"), indent=1)
print("written", NB, len(cells), "cells")
