"""low_alt 2.4.0: B's tile indexes, built by code/preprocess (the source package's B map preprocessing) and checked at serve.

Source: `final_low_jet` (6 Dec code.tar, sha256 c55aa729...), `code/run_f2.sh` steps `overviews`, `B_index` and the whitening that
pipeline.locate.Index learns on first load (`final_pipeline.py whiten`). The steps run B's own code, vendored unchanged in
third_party/b_backend/samf_cfog (`scripts/final_pipeline.py`, `pipeline/build_index.py`, `pipeline/embedders.py`, `SAMF-work/SAMF`,
`models/dinov2-base/config.json`), in a separate interpreter as B's worker does (B's package names collide with low_alt's).

    build(maps, models, log, log_path)   -> summary dict        (code/preprocess, via low_alt.preprocess.run)
    check(pre, map_dir)                  -> list of missing items (serve start-up, via low_alt.assets.check)
    pipe_config(models, i1, i2, ...)     -> B's PipeConfig dict   (the one place; also used by locate._start_b)

Writes <preprocess>/low_alt/B/:
    idx_d1/     SAMF-D1 tile index: manifest.json, L<size>.x<k>.npz shards, whiten_d1024.npz   (= the package's assets/<site>/B/idx_d1)
    idx_cfga/   Config A tile index, same layout                                               (= assets/<site>/B/idx_cfga)
    maps/       VRTs of the map files with external overviews (run_f2.sh builds the overviews inside the map files; /data/map is read-only)
    cfg_B.json  the config the index was built with;  b_manifest.json  what was built (map files, sizes, seconds)

Differences from run_f2.sh, all forced by the container (the code it runs is unchanged):
  - area `--whole` (every map position with data) instead of `--meta <frames csv>`: preprocessing sees the map only, never the frames;
  - `--max-size 3620` always: run_f2.sh's rule is 3620 when the site has frames above 600 m, else 640, and low_alt answers frames up to the
    router's split (750 m by default);
  - overviews into maps/<rel>.vrt(.ovr) beside a VRT of each map, same levels, resampling and compression as run_f2.sh; if that fails the
    index reads the map files without overviews (a WARNING; reads are slower, the larger tiles' pixels are averaged from full resolution).
"""
import json
import os
import subprocess
import sys
import time

from . import config

HERE = os.path.dirname(os.path.abspath(__file__))
B_HOME = os.path.join(HERE, "third_party", "b_backend")
BROOT = os.path.join(B_HOME, "samf_cfog")
FINAL_PIPELINE = os.path.join(BROOT, "scripts", "final_pipeline.py")
SUBDIR = "B"                                          # = f2.json b.index_subdir
INDEXES = ("idx_d1", "idx_cfga")
MAX_SIZE_M = 3620.0                                   # run_f2.sh NMAX for a site with frames above 600 m
WHITEN_DIM = 1024
OVERVIEWS = [2, 4, 8, 16, 32, 64]                     # run_f2.sh step `overviews`
MANIFEST = "b_manifest.json"


def pipe_config(models, i1, i2, radius_m=5000.0, budget_s=8.5):
    """B's PipeConfig (run_f2.sh cfg_B.json) with this container's model and index paths."""
    return dict(samf_ckpt=os.path.join(models, "samf_d1", "D1bestmodel.pth"), index_dir=i1, radius_m=float(radius_m), device="cuda",
                batch=64, whiten_dim=WHITEN_DIM, whiten_sample=40000, time_budget_s=float(budget_s), block_grid=5, derived_eps=1.0 / 3.0,
                log_all_crops=False, max_checks=50, pool_mult=1.0, check_margin_frac=0.4, check_rot_range=12.0, check_scale_range=0.12,
                check_tol_px=3.0, check_search="climb", retrieval_models=["d1", "configa"], fusion="avgraw",
                configa_ckpt=os.path.join(models, "configA", "ckpt_best.pth"), index_configa=i2, prep_mode="madcow",
                restormer_ckpt=os.path.join(models, "thermal", "restormer_thermal_merged.pth"), wallis=True, budget_after_prep=True)


def writable_torch_home(torch_home):
    """B's Config A calls torch.hub.load("facebookresearch/dinov2", trust_repo=True), which writes <TORCH_HOME>/hub/trusted_list; /data/models
    is read-only, so that raised OSError (build and B's worker). A scratch TORCH_HOME whose hub/ links to the models' hub/ entries plus a
    trusted_list holding the one owner this repo is loaded from. Returns its path (torch_home itself when it has no hub/)."""
    src = os.path.join(torch_home, "hub")
    if not os.path.isdir(src):
        return torch_home
    dst = os.path.join(config.SCRATCH, "low_alt_torch_home")
    os.makedirs(os.path.join(dst, "hub"), exist_ok=True)
    for name in os.listdir(src):
        link = os.path.join(dst, "hub", name)
        if name != "trusted_list" and not os.path.lexists(link):
            os.symlink(os.path.join(src, name), link)
    with open(os.path.join(dst, "hub", "trusted_list"), "w") as fh:
        fh.write("facebookresearch\n")
    return dst


def _env(models):
    """B's interpreter: only B's folders and stubs on the path (no faiss / pandas / googledrivedownloader in the image), offline."""
    e = {k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("GEOLOC_PREP")}
    e.update(PYTHONPATH=os.path.join(B_HOME, "stubs"), TORCH_HOME=writable_torch_home(os.path.join(models, "torch")), PYTHONUNBUFFERED="1",
             PYTHONUTF8="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return e


def _run(label, args, models, log, log_path):
    cmd = [sys.executable, FINAL_PIPELINE, *map(str, args)]
    log(f"[low_alt B {label}] start: {' '.join(cmd)}")
    t0 = time.time()
    with open(log_path, "ab") as fh:
        rc = subprocess.run(cmd, env=_env(models), cwd=BROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
    secs = time.time() - t0
    log(f"[low_alt B {label}] {'done' if rc == 0 else 'FAILED rc=' + str(rc)} in {secs / 60:.1f} min")
    if rc:
        raise RuntimeError(f"low_alt B step {label} failed with exit code {rc}; see {log_path}")
    return secs


def _overview_maps(maps, out, log):
    """VRT + external overviews per map (run_f2.sh builds the same overviews inside the map). Returns the paths to index, which keep
    each map's folder name (build_index.scene_id). On any failure: the original map files, with a WARNING."""
    import rasterio
    import rasterio.shutil
    from rasterio.enums import Resampling
    vrts = []
    try:
        for m in maps:
            rel = os.path.relpath(m, config.MAP)
            v = os.path.join(out, os.path.splitext(rel)[0] + ".vrt")
            os.makedirs(os.path.dirname(v), exist_ok=True)
            if not os.path.exists(v + ".done"):
                for f in (v, v + ".ovr"):
                    if os.path.exists(f):
                        os.remove(f)
                rasterio.shutil.copy(m, v, driver="VRT")
                with rasterio.Env(COMPRESS_OVERVIEW="DEFLATE", BIGTIFF_OVERVIEW="YES", GDAL_CACHEMAX=4096, GDAL_NUM_THREADS="ALL_CPUS"):
                    with rasterio.open(v, "r+") as r:
                        r.build_overviews(OVERVIEWS, Resampling.average)
                open(v + ".done", "w").close()
            vrts.append(v)
        return vrts, True
    except Exception as e:  # noqa: BLE001
        log(f"[low_alt B overviews] WARNING: {type(e).__name__}: {e}; the index reads the map files without overviews")
        return list(maps), False


def build(maps, models, log, log_path):
    """run_f2.sh's B map preprocessing for every map: overviews, `final_pipeline.py index` (both models, --whole, --max-size 3620),
    `final_pipeline.py whiten` (whiten_d1024.npz in each index). Resumable (build_index skips finished sizes). Raises on failure."""
    out = os.path.join(config.PREPROCESS, SUBDIR)
    os.makedirs(out, exist_ok=True)
    maps = sorted(maps)                                # run_f2.sh: find | sort; B's worker opens sorted(maps) too
    secs = {}
    t0 = time.time()
    src, ovr = _overview_maps(maps, os.path.join(out, "maps"), log)
    secs["overviews"] = time.time() - t0
    i1, i2 = (os.path.join(out, i) for i in INDEXES)
    cfg_path = os.path.join(out, "cfg_B.json")
    with open(cfg_path, "w") as fh:
        json.dump(pipe_config(models, i1, i2), fh, indent=1)
    secs["index"] = _run("index", ["index", "--config", cfg_path, "--map", ",".join(src), "--whole", "--max-size", MAX_SIZE_M],
                         models, log, log_path)
    secs["whiten"] = _run("whiten", ["whiten", "--config", cfg_path], models, log, log_path)
    sizes = {}
    for i in INDEXES:
        with open(os.path.join(out, i, "manifest.json")) as fh:
            sizes[i] = json.load(fh)["sizes"]
    nbytes = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(out) for f in fs)
    man = dict(finished=time.strftime("%Y-%m-%d %H:%M:%S"), map_files=[os.path.relpath(m, config.MAP) for m in maps],
               overviews=ovr, area="whole", max_size_m=MAX_SIZE_M, whiten_dim=WHITEN_DIM, sizes=sizes, seconds=secs, bytes=nbytes)
    with open(os.path.join(out, MANIFEST), "w") as fh:
        json.dump(man, fh, indent=1)
    log(f"[low_alt B] indexes built: {', '.join(f'{k} {len(v)} sizes' for k, v in sizes.items())}, {nbytes / 2**30:.2f} GB, "
        f"{sum(secs.values()) / 60:.1f} min")
    return man


def export_circle(models, log, log_path):
    """2.5.0: each index's whitened rows as flat .npy under <index>/circle/ (third_party/b_backend/circle_index.py, B's interpreter), for
    the worker's per-frame circle reads. Optional for serve: without it the worker loads the whole index as before."""
    out = os.path.join(config.PREPROCESS, SUBDIR)
    cmd = [sys.executable, os.path.join(B_HOME, "circle_index.py"), os.path.join(out, "cfg_B.json")]
    log(f"[low_alt B circle] start: {' '.join(cmd)}")
    t0 = time.time()
    with open(log_path, "ab") as fh:
        rc = subprocess.run(cmd, env=_env(models), cwd=BROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
    log(f"[low_alt B circle] {'done' if rc == 0 else 'FAILED rc=' + str(rc)} in {(time.time() - t0) / 60:.1f} min")
    if rc:
        raise RuntimeError(f"low_alt B step circle failed with exit code {rc}; see {log_path}")


def check(pre, map_dir, subdir=SUBDIR):
    """Missing or incomplete parts of B's indexes as human-readable items ([] = complete): b_manifest.json for the current map files,
    and per index manifest.json, the shard files of every size it lists, and whiten_d1024.npz with that size's mean and projection."""
    from . import serve_support as S
    out = os.path.join(pre, subdir)
    missing = []
    mp = os.path.join(out, MANIFEST)
    try:
        with open(mp) as fh:
            built = sorted(json.load(fh).get("map_files") or [])
    except (OSError, ValueError, AttributeError) as e:
        return [f"{mp} (B's indexes not built by code/preprocess: {type(e).__name__})"]
    now = sorted(os.path.relpath(m, map_dir) for m in S.map_files(map_dir))
    if built != now:
        missing.append(f"B indexes for the current map files: built for {built}, {map_dir} has {now}")
    for i in INDEXES:
        d = os.path.join(out, i)
        try:
            with open(os.path.join(d, "manifest.json")) as fh:
                sizes = json.load(fh)["sizes"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            missing.append(f"{d}/manifest.json ({type(e).__name__})")
            continue
        if not sizes:
            missing.append(f"{d}: no tile sizes")
        names = set(os.listdir(d))
        gaps = [L for L in sizes if f"L{L}.npz" not in names and not any(n.startswith(f"L{L}.x") and n.endswith(".npz") for n in names)]
        if gaps:
            missing.append(f"{d}: shards of sizes {gaps}")
        w = os.path.join(d, f"whiten_d{WHITEN_DIM}.npz")
        try:
            import numpy as np
            with np.load(w) as z:
                keys = set(z.files)
        except (OSError, ValueError) as e:
            missing.append(f"{w} ({type(e).__name__})")
            continue
        nw = [L for L in sizes if f"mu_{float(L):g}" not in keys or f"W_{float(L):g}" not in keys]
        if nw:
            missing.append(f"{w}: no whitening for sizes {nw}")
    return missing
