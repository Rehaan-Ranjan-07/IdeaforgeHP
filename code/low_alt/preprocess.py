# low_alt 1.0.0 (2026-12-04). Ported from p1_pipeline (aquibvishesh @ 4f7a57d) code/preprocess (the script, now a module that
# code/preprocess calls after high_alt); changed: folders from low_alt.config (writes <preprocess>/low_alt/), mapprep/ inside
# low_alt/, the log function and log file passed in by code/preprocess, the folder overrides passed to the children,
# low_alt.versions() added to map_manifest.json. Steps, flags, child environment and order unchanged.
"""Low-altitude map preprocessing. interface/SPEC.md section 4 / end-term FAQ 4.

    run(log, log_path)        called by /data/code/preprocess (no arguments, no manual steps, no network)

Runs once per map on the organisers' GPU server (x86_64, NVIDIA). /data/map, /data/code, /data/models are read-only; /data/preprocess is
writable; the log goes to /data/preprocess/preprocess.log. It uses ONLY the map and our frozen code/models (no test frame exists here).

What it writes under <preprocess>/low_alt/ (the same steps and settings as the validated run, tiling the WHOLE map instead of only around
the test frames):

    pyramid/*.tif          shrunk copies of the map (x2 ... x64)                       mapprep/q00_pyramid.py
    samf/tiles/L*.npz      tile bank + SAMF embeddings, 10 levels (160 m ... 3.6 km)   mapprep/q02_tiles.py --whole-map
    cfga/tiles/L*.npz      the same tiles embedded with Config A                        mapprep/q02_tiles.py --whole-map
    whiten/*.npz           PCA whitening learned from the two banks (levels with >= 3000 tiles)   mapprep/learn_whiten.py
    map_manifest.json      what was built, sizes, seconds, versions

Deterministic: fixed seeds, sorted scan order, no network. A re-run resumes: a finished pyramid copy or tile level is skipped.
Every step needs CUDA (the tile steps run with --gpu-prep on and refuse to start without it).
"""
import json
import os
import subprocess
import sys
import time

from . import config, versions
from . import serve_support as S

HERE = os.path.dirname(os.path.abspath(__file__))
PRE = config.PREPROCESS
MAPPREP = os.path.join(HERE, "mapprep")
TILE_FLAGS = ["--whole-map", "--gpu-prep", "on", "--read-workers", "6", "--batch", "128", "--prefetch-gb", "3"]


def env_for(out_dir):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("GEOLOC_", "SAMF_", "NETVLAD_"))}
    e.update({
        "SAMF_EVAL_MAP_DIR": config.MAP, "SAMF_EVAL_MODELS": os.path.join(config.MODELS, "samf"),
        "TORCH_HOME": os.path.join(config.MODELS, "torch"), "GEOLOC_CONFIGA_CKPT": os.path.join(config.MODELS, "configA", "ckpt_best.pth"),
        "GEOLOC_TAD": "off", "GEOLOC_PYR_X2": "1", "SAMF_EVAL_N_LEVELS": "10",
        "SAMF_EVAL_PYRAMID_DIR": os.path.join(PRE, "pyramid"), "SAMF_EVAL_OUT": out_dir,
        "GEOLOC_SAMF_BATCH": "64", "GEOLOC_CONFIGA_BATCH": "128", "GEOLOC_GPU_PREP_MAX_PX": "100000000",
        "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    # Port: the folder overrides survive the GEOLOC_* strip above, resolved, so low_alt.config in a child names the same folders as
    # here (local tests write where they should). Every other GEOLOC_* experiment switch is still stripped, as in the source.
    e.update({"GEOLOC_MAP_DIR": config.MAP, "GEOLOC_MODELS_DIR": config.MODELS_ROOT, "GEOLOC_PREPROCESS_DIR": config.PREPROCESS_ROOT})
    return e


def step(label, cmd, out_dir, log, log_path):
    log(f"[low_alt {label}] start: {' '.join(cmd)}")
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    with open(log_path, "ab") as fh:
        rc = subprocess.run(cmd, env=env_for(out_dir), cwd=MAPPREP, stdout=fh, stderr=subprocess.STDOUT).returncode
    secs = time.time() - t0
    log(f"[low_alt {label}] {'done' if rc == 0 else 'FAILED rc=' + str(rc)} in {secs / 60:.1f} min")
    if rc:
        raise RuntimeError(f"low_alt step {label} failed with exit code {rc}; see {log_path}")
    return secs


def folder_bytes(d):
    return sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(d) for f in fs) if os.path.isdir(d) else 0


def run(log, log_path):
    """All low_alt steps in order; the first failing step raises (later steps need its output). Returns the manifest dict."""
    os.makedirs(PRE, exist_ok=True)
    py = sys.executable
    maps = S.map_files(config.MAP)
    if not maps:
        raise FileNotFoundError(f"no GeoTIFF under {config.MAP}")
    log(f"low_alt preprocess start: {len(maps)} map file(s), {sum(os.path.getsize(m) for m in maps) / 2**30:.1f} GB, "
        f"map {config.MAP}, models {config.MODELS}, out {PRE}")
    secs = {}
    secs["pyramid"] = step("pyramid", [py, "q00_pyramid.py"], os.path.join(PRE, "samf"), log, log_path)
    secs["tiles_samf"] = step("tiles SAMF", [py, "q02_tiles.py", *TILE_FLAGS], os.path.join(PRE, "samf"), log, log_path)
    secs["tiles_cfga"] = step("tiles Config A", [py, "run_with_configA.py", "q02_tiles.py", *TILE_FLAGS], os.path.join(PRE, "cfga"),
                              log, log_path)
    secs["whiten"] = step("whitening", [py, "learn_whiten.py", "--tiles", "samf", os.path.join(PRE, "samf", "tiles"),
                                        "--tiles", "cfga", os.path.join(PRE, "cfga", "tiles"), "--out", os.path.join(PRE, "whiten")],
                          os.path.join(PRE, "whiten"), log, log_path)
    sizes = {d: folder_bytes(os.path.join(PRE, d)) for d in ("pyramid", "samf", "cfga", "whiten")}
    man = dict(finished=time.strftime("%Y-%m-%d %H:%M:%S"), map_files=[os.path.relpath(m, config.MAP) for m in maps],
               seconds=secs, bytes=sizes, total_bytes=sum(sizes.values()), levels=len(os.listdir(os.path.join(PRE, "samf", "tiles"))),
               versions=versions())
    with open(os.path.join(PRE, "map_manifest.json"), "w") as fh:
        json.dump(man, fh, indent=1)
    log(f"low_alt preprocess done: {man['total_bytes'] / 2**30:.2f} GB, {sum(secs.values()) / 60:.1f} min")
    return man
