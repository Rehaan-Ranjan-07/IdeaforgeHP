"""Writes final_pipeline_check_colab.ipynb (next to the samf_cfog folder): the FULL D1 + Config A pipeline on Pokaran (<500 m), Dahisar and Changsha with
the final pipeline (defaults of settings.py: no adaptive K, margin 0.4 x tile, scales 0.88-1.12 searched by climbing from 1.00), compared paired against the frozen runs that already sit on Drive.
Needs desert_full_test_colab.ipynb next to it (its Drive / library cells are reused)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = json.load(open(ROOT.parent / "desert_full_test_colab.ipynb", encoding="utf-8"))["cells"]
NB = ROOT.parent / "final_pipeline_check_colab.ipynb"
cells = []
NL = chr(10)


def md(s):
    cells.append(dict(cell_type="markdown", metadata={}, source=s.strip(NL).splitlines(True)))


def code(s):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip(NL).splitlines(True)))


md("""
# Final pipeline check: D1 + Config A on Pokaran and Dahisar, `blocks_wide`, against the frozen runs

The pipeline as it is now in `settings.py` (the defaults), compared paired against the frozen runs that already sit on Drive (same frames, same moved starts).

| part | frozen runs (baseline) | now |
|---|---|---|
| adaptive K (gap 0.04) | 8 places if the best leads by 0.04, else 50 | removed: the search returns 50 places, no cut |
| CFOG window margin | max(60 m, 0.3 x tile) | 0.4 x tile (= the tile step = the retrieval hit radius; Dahisar: a place is within 0.3 / 0.4 / 0.5 x tile of the truth for 83 / 89 / 90 % of frames) |
| CFOG scales | 1.00 / 1.04 / 1.08 / 1.12 (coarse-to-fine) | scales 0.88 .. 1.12 and headings -12 .. +12 deg, the STEP derived per frame from its reach (step = 2 x 3 px / reach_px: 1.5 deg and 2.4 % for a 205 px reach), searched by climbing: first pass every 2nd heading at 1.00 only, then the walk over headings x scales moves up or down the list toward the better score |

**One variant, `blocks_wide` (the current best pipeline, see PIPELINE_CURRENT_AND_CHANGES.md), runs on Pokaran (178 frames below 500 m) and Dahisar (500 frames), each compared with its frozen baseline.** It has the new margin, scale lists, derived steps and climb search, **no pose refinement**, **candidate pool 75 before the CFOG ordering (50 search + 25 vote hits), the first 50 kept**, and:
- `blocks_wide`: **none of B's numbers, no score / lead / outlier test**. After every check the current best place's frame is cut into 5 x 5 non-overlapping blocks (a choice); each block is matched on its own over the WHOLE map window of the check, and AGREES if it lands within sigma (the scoring sigma, in pixels) of the whole-frame answer. If the place is wrong a block lands at a random spot of its A placements, so it agrees with p0 = pi sigma^2 / A, and k of n agreeing by luck has probability P = BinomialTail(k; n, p0); sig = -log10 P. Stop and answer when sig >= log10(places / eps), eps = 1/3 (+10 against -20 breaks even at P(right) = 2/3; Bonferroni over the 50 places; about 2.2), no correction term. Otherwise check the next place; at the time budget or after all places: no match. After the decision (not counted in total_s) the evidence of EVERY checked place is saved (`cands['blocks']`: e, n, score, order, sig, n_agree, n_use, p0).
- Earlier results of this variant: Dahisar 0.768 (baseline 0.825, about 0.814 without the refinement it no longer has), 4 wrong answers (baseline 4), median 4.75 s; Pokaran 0.696 (baseline 0.765, about 0.722 without refinement), 1 wrong (baseline 0), median 5.22 s. A pool of 150 (`blocks_wide_pool2`) raised truth-in-list but added wrong answers (Dahisar 6, Pokaran 4), so the pool stays 75.
- Use of this notebook: re-run / reproduce, or add `changsha` to SITES for the third-site check. Compare `over8`, `no_match`, `median_s` and `truth_in_places` with the numbers above. Do not change a setting after looking at a result.

Every other setting is identical: indexes, whitening (1024), fusion (avgraw), madcow preprocessing, vote, moved starts (seed 0). The baselines are read from Drive, not rerun.
**Time budget** is the same as the baseline of each site (8.5 s Dahisar / Pokaran, 60 s Changsha). **Do not change a setting after looking at the result.**

**What the earlier test showed (Dahisar, derived = 7-value scale list + margin 0.5 + K off):** 0.801 against 0.825; the loss came from time (median 9.1 s against 7.0 s, 18 more frames stopped by the 8.5 s budget), not from retrieval or wrong answers.
This run tests the cheaper version: the margin 0.4 and the full scale list searched by climbing from 1.00 (simulated tries per place: 25 for a 205 px reach against 22 for the old lists; not measured on frames, so compare median_s / p90_s).

**Order of work (each site: set up, smoke test, full run, paired table):** Pokaran then Dahisar: about 15 min + 45 min for this variant (Changsha is not in this notebook). Resumable; after a disconnect rerun the cells. The local data of a finished site is deleted before the next one starts (disk).
**Needs on Drive (`newdataet1`):** the new `samf_cfog_code.zip`; the D1 and Config A checkpoints; `restormer_thermal_merged.pth`; every site's maps, frames, D1 and Config A indexes and the baseline results listed in the settings cell.
""")
md("## 1. Settings")
code("""
DRIVE    = "/content/drive/MyDrive/newdataet1"
CODE_ZIP = f"{DRIVE}/samf_cfog_code.zip"
CKPT     = "/content/drive/MyDrive/samf-colab/runs/D1/thermal-uav-paired/best_model.pth"          # D1
CONFIGA_CKPT = f"{DRIVE}/models/configA_ckpt_best.zip"
RESTORMER_W  = f"{DRIVE}/restormer_thermal_merged.pth"

SITES = ["pokaran", "dahisar"]      # this check: Pokaran and Dahisar (Changsha is not in this notebook)
VARIANT_LIST = "blocks_wide"      # blocks_wide = the current best pipeline (see the text above)
OFFSET_M, SEED, RADIUS_M = 5000.0, 0, 5000.0
RESULTS = f"{DRIVE}/results/final_pipeline_check"
WORK = "/content/samf_cfog"
LOC  = "/content/changsha"

# per site: the Config A index, the baseline run to compare with, the frames to run, the check budget of that baseline
SITE = {
    "pokaran":  dict(index_configa=f"{DRIVE}/index_r5000_configA_lt500", baseline=f"{DRIVE}/results/pokaran_d1_configa/run/default",
                     alt_max=500.0, budget=8.5),
    "dahisar":  dict(index_configa=f"{DRIVE}/dahisar/index_r5000_configA", baseline=f"{DRIVE}/results/embedder_full_dahisar_madcow/run_d1_configa/default",
                     alt_max=500.0, budget=8.5),
    "changsha": dict(index_configa=f"{DRIVE}/changsha/index_configA", baseline=f"{DRIVE}/changsha/results_madcow/run_d1_configa/default",
                     alt_max=1000.0, budget=60.0),
}
CH           = f"{DRIVE}/changsha"
REF_RGB      = f"{CH}/ref.tif"
BAND_DRIVE   = f"{CH}/BAND_gray.tif"
JSON_SAMPLE  = f"{CH}/test_Thermal_sample500.json"
FRAMES_DRIVE = f"{CH}/test_frames"
INDEX_D1_CH  = f"{CH}/index_d1"
SCALE        = 0.25                # Changsha frames shrunk 4x, as in the baseline run
ALT_MAX = 1000.0                   # used by the Pokaran / Dahisar setup (moved starts built below 1000 m, as in every earlier run)
EXTRA_CFG = dict(prep_mode="madcow", restormer_ckpt=RESTORMER_W, wallis=True, dem_path="", budget_after_prep=True, configa_ckpt=CONFIGA_CKPT)
""")
md("## 2. Drive, GPU")
cells.append(OLD[4])
code("""
need = [CONFIGA_CKPT, RESTORMER_W, CODE_ZIP]
for s in SITES:
    need += [f"{SITE[s]['index_configa']}/manifest.json", f"{SITE[s]['baseline']}/predictions.csv"]
if "pokaran" in SITES:
    need += [f"{DRIVE}/index_r5000/manifest.json", f"{DRIVE}/d1.zip"]
if "dahisar" in SITES:
    need += [f"{DRIVE}/dahisar/index_r5000/manifest.json", f"{DRIVE}/dahisar/d1.zip"]
if "changsha" in SITES:
    need += [f"{INDEX_D1_CH}/manifest.json", BAND_DRIVE, JSON_SAMPLE, FRAMES_DRIVE]
for f in need:
    print(("OK      " if os.path.exists(f) else "MISSING ") + f)
assert all(os.path.exists(f) for f in need), "something is missing"
""")
md("## 3. Libraries, code, helpers")
lib = "".join(OLD[6]["source"])
old = "!pip -q install rasterio pyproj timm==1.0.22 faiss-cpu einops"
assert old in lib
lib = lib.replace(old, old + " peft" + NL + "!pip -q uninstall -y torchao      # Colab's torchao is older than peft needs; peft skips it when it is absent")
old = 'json.dump(dict(samf_ckpt=CKPT, index_dir=c["index"], radius_m=RADIUS_M, device="cuda", batch=64), open(cfg, "w"), indent=1)'
assert old in lib
lib = lib.replace(old, 'json.dump(dict(samf_ckpt=CKPT, index_dir=c["index"], radius_m=RADIUS_M, device="cuda", batch=64, **EXTRA_CFG), open(cfg, "w"), indent=1)')
cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=lib.splitlines(True)))
code("""
import cv2, torch, peft, sys
sys.path.insert(0, WORK)
import pandas as pd, numpy as np
print("opencv", cv2.__version__, "| torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| peft", peft.__version__)
from pipeline.variants import VARIANTS as _V
from pipeline.settings import PipeConfig
print({k: _V[k] for k in ("default", "blocks_wide")}, "| margin", PipeConfig().check_margin_frac, "| ranges", PipeConfig().check_rot_range, PipeConfig().check_scale_range, "| tol_px", PipeConfig().check_tol_px, "| search", PipeConfig().check_search, "| adapt_k" , hasattr(PipeConfig(), "adapt_k"))   # must print margin 0.4, ranges 12.0 0.12, tol_px 3.0, search climb, adapt_k False (else the code zip is old)

def site_cfg(D, name, index_d1):
    # the run config of one site: D1 + Config A, avgraw, the baseline's check budget; everything else as in the frozen runs
    c = dict(samf_ckpt=CKPT, index_dir=index_d1, index_configa=SITE[name]["index_configa"], retrieval_models=["d1", "configa"], fusion="avgraw",
             radius_m=RADIUS_M, device="cuda", batch=64, time_budget_s=SITE[name]["budget"], **EXTRA_CFG)
    p = f"{WORK}/cfg_run_{name}.json"
    json.dump(c, open(p, "w"), indent=1)
    D["cfg"] = p
    print(name, {k: c[k] for k in ("retrieval_models", "fusion", "index_dir", "index_configa", "time_budget_s", "prep_mode")})

def run_site(D, name, n, out, variants):
    sh(f"python -m pipeline.variants --images {D['images']} --meta {D['meta']} --map {D['maps']} --config {D['cfg']} "
       f"--out-root {out} --variants {variants} --n {n} --alt-max {SITE[name]['alt_max']}")

def smoke(D, name):
    run_site(D, name, 6, f"{RESULTS}/{name}/smoke", VARIANT_LIST)
    for v in VARIANT_LIST.split(","):
        p = pd.read_csv(f"{RESULTS}/{name}/smoke/{v}/predictions.csv")
        print(f"[{v}]", p.status.value_counts().to_dict(), "| reasons:", p.reason.fillna("").value_counts().head(4).to_dict(), "| stop:", p.stop.fillna("").tolist())
        print("   size_m:", p.size_m.tolist(), "| total_s:", p.total_s.round(1).tolist(), "| chosen scale:", p.scale.round(2).tolist())

def tables(D, name):
    root = f"{RESULTS}/{name}/compare"
    os.makedirs(root, exist_ok=True)
    shutil.copytree(SITE[name]["baseline"], f"{root}/base", dirs_exist_ok=True)
    for v in VARIANT_LIST.split(","):
        shutil.copytree(f"{RESULTS}/{name}/run/{v}", f"{root}/{v}", dirs_exist_ok=True)
    if os.path.exists(f"{RESULTS}/{name}/run/blocks_wide") and "blocks_wide" not in VARIANT_LIST.split(","):
        shutil.copytree(f"{RESULTS}/{name}/run/blocks_wide", f"{root}/blocks_wide", dirs_exist_ok=True)       # the earlier run, for the paired table
    sh(f"python -m pipeline.compare --root {root} --meta {D['meta']} --map {D['maps']} --name {name}")
    pd.set_option("display.width", 250, "display.max_columns", 40)
    A = pd.read_csv(f"{root}/comparison.csv")
    cols = ["band", "variant", "frames", "ps_accuracy", "vs_base", "better", "worse", "s1_plus10", "over8_minus20", "no_match",
            "truth_in_search", "truth_in_places", "median_s", "p90_s"]
    print(A[[c for c in cols if c in A.columns]].to_string(index=False))
    return root

def diagnostics(name, root):
    # no truth needed: chosen CFOG scale, number of checks and stop reasons, baseline vs final
    for v in ["base"] + VARIANT_LIST.split(","):
        p = pd.read_csv(f"{root}/{v}/predictions.csv")
        a = p[p.status == "ok"]
        print(f"[{name} {v}] answered {len(a)}/{len(p)} | chosen scale of answered:", a.scale.round(2).value_counts().sort_index().to_dict())
        print(f"   checks: median {p.n_checked.median():.0f}, mean {p.n_checked.mean():.1f} | stop:",
              p.stop.fillna("").str.replace(r" after \\d+", "", regex=True).value_counts().to_dict(), f"| total_s median {p.total_s.median():.1f}, p90 {p.total_s.quantile(0.9):.1f}")
        print("   refusal reasons:", p[p.status != "ok"].reason.fillna("").value_counts().to_dict())

def cleanup(path):
    shutil.rmtree(path, ignore_errors=True)
    print("deleted", path, f"| free disk {shutil.disk_usage('/content').free / 1e9:.0f} GB")
""")

# ---------------------------------------------------------------- Pokaran
md("## POKARAN (frames below 500 m: 178)")
code("""
if "pokaran" in SITES:
    ALT_MAX = 1000.0
    DP = setup_dataset("desert")
    site_cfg(DP, "pokaran", f"{DRIVE}/index_r5000")
""")
md("### Smoke test (6 frames, ~5 min): look for 'error:' reasons, size_m, and chosen scales")
code("""
if "pokaran" in SITES:
    smoke(DP, "pokaran")
""")
md("### Full run")
code("""
if "pokaran" in SITES:
    run_site(DP, "pokaran", 0, f"{RESULTS}/pokaran/run", VARIANT_LIST)
""")
md("### Paired table against the frozen run, and the diagnostics")
code("""
if "pokaran" in SITES:
    root_pok = tables(DP, "pokaran")
    diagnostics("pokaran", root_pok)
    cleanup(DS["desert"]["data"])
""")

# ---------------------------------------------------------------- Dahisar
md("## DAHISAR (500 frames)")
code("""
if "dahisar" in SITES:
    DD = setup_dataset("dahisar")
    site_cfg(DD, "dahisar", f"{DRIVE}/dahisar/index_r5000")
""")
md("### Smoke test (6 frames)")
code("""
if "dahisar" in SITES:
    smoke(DD, "dahisar")
""")
md("### Full run")
code("""
if "dahisar" in SITES:
    run_site(DD, "dahisar", 0, f"{RESULTS}/dahisar/run", VARIANT_LIST)
""")
md("### Paired table and diagnostics")
code("""
if "dahisar" in SITES:
    root_dah = tables(DD, "dahisar")
    diagnostics("dahisar", root_dah)
    cleanup(DS["dahisar"]["data"])
""")

# ---------------------------------------------------------------- Changsha
md("## CHANGSHA (500 frames, 320 x 256, budget 60 s like the baseline)")
code("""
if "changsha" in SITES:
    os.makedirs(LOC, exist_ok=True)
    BAND = f"{LOC}/BAND.tif"
    if not os.path.exists(BAND):
        t = time.time(); shutil.copy(BAND_DRIVE, BAND); print(f"copied the grey map in {time.time() - t:.0f} s")
    sh(f"python -m prep.overviews {BAND}")
    META0, META = f"{WORK}/changsha_meta0.csv", f"{WORK}/changsha_meta_moved.csv"
    assert sh(f"python -m pipeline.convert_changsha meta --json {JSON_SAMPLE} --scale {SCALE} --out {META0}") == 0
    assert sh(f"python -m pipeline.make_offset --meta {META0} --offset-m {OFFSET_M} --seed {SEED} --out {META}") == 0
    FR_RAW, FR = f"{LOC}/frames_raw", f"{LOC}/frames"
    os.makedirs(FR_RAW, exist_ok=True)
    for fn in os.listdir(FRAMES_DRIVE):
        if not os.path.exists(f"{FR_RAW}/{fn}"):
            shutil.copy(f"{FRAMES_DRIVE}/{fn}", f"{FR_RAW}/{fn}")
    assert sh(f"python -m pipeline.convert_changsha frames --src {FR_RAW} --dst {FR} --scale {SCALE}") == 0
    m = pd.read_csv(META)
    missing = [f for f in m.filename if not os.path.exists(f"{FR}/{f}")]
    assert not missing, "frames missing: " + str(missing[:3])
    DC = dict(name="changsha", maps=BAND, images=FR, meta=META, cfg=None, out=f"{RESULTS}/changsha")
    site_cfg(DC, "changsha", INDEX_D1_CH)
""")
md("### Smoke test (6 frames)")
code("""
if "changsha" in SITES:
    smoke(DC, "changsha")
""")
md("### Full run")
code("""
if "changsha" in SITES:
    run_site(DC, "changsha", 0, f"{RESULTS}/changsha/run", VARIANT_LIST)
""")
md("### Paired table and diagnostics")
code("""
if "changsha" in SITES:
    root_ch = tables(DC, "changsha")
    diagnostics("changsha", root_ch)
""")

# ---------------------------------------------------------------- summary
md("## Summary (copy this back)")
code("""
rows = []
for s in SITES:
    A = pd.read_csv(f"{RESULTS}/{s}/compare/comparison.csv")
    A = A[A.band == "all"]
    for _, r in A.iterrows():
        rows.append(dict(site=s, run=r["variant"], frames=r["frames"], ps_accuracy=r["ps_accuracy"], vs_base=r.get("vs_base"),
                         over8=r.get("over8_minus20"), no_match=r.get("no_match"), median_s=r.get("median_s"), p90_s=r.get("p90_s")))
pd.set_option("display.width", 250, "display.max_columns", 40)
S = pd.DataFrame(rows)
print(S.to_string(index=False))
S.to_csv(f"{RESULTS}/summary.csv", index=False)
""")
md("""
## How to read it (decide before looking)
- `vs_base` is the paired ps_accuracy change of the final pipeline against the frozen run on the same frames. Differences below about 0.01-0.02 are noise (500 frames: one frame = 0.002; Pokaran 178 frames: 0.006).
- Good: within that noise, `over8` (the -20 cases) does not rise, the time stays close to the baseline (median_s, p90_s; the Jetson limit is 30 s per frame), and the frames stopped by the time budget (`stop` counts) do not rise much.
- The diagnostics show the chosen scales: 0.88 / 0.92 / 0.96 should appear on Changsha, hardly on Dahisar. Many answers on 0.88 or 1.12 mean the list is too narrow. Compare median_s / p90_s with the baseline: the climb should not be slower.
- Send back: `summary.csv`, each site's `compare/comparison.csv`, and the diagnostics lines.
""")
# keep only the sections of the sites that are run in this notebook (the others would be no-ops behind `if "<site>" in SITES`)
KEEP_SITES = ["pokaran", "dahisar"]
_marks = {"pokaran": "## POKARAN", "dahisar": "## DAHISAR", "changsha": "## CHANGSHA"}
_src = lambda c: "".join(c["source"])
_idx = {k: next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and _src(c).startswith(v)) for k, v in _marks.items()}
_end = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and _src(c).startswith("## Summary"))
_bounds = sorted(list(_idx.values()) + [_end])
_drop = set()
for _k, _i in _idx.items():
    if _k not in KEEP_SITES:
        _drop.update(range(_i, next(b for b in _bounds if b > _i)))
cells = [c for i, c in enumerate(cells) if i not in _drop]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python"), accelerator="GPU", colab=dict(provenance=[], gpuType="T4")),
          nbformat=4, nbformat_minor=5)
json.dump(nb, open(NB, "w", encoding="utf-8"), indent=1)
print("written", NB, len(cells), "cells")
