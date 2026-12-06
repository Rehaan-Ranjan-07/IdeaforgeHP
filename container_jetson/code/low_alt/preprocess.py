"""Low-altitude map preprocessing (interface/SPEC.md section 4).

    run(log, log_path)        called by /data/code/preprocess

Runs once per map on the organisers' GPU server. /data/preprocess is the only writable folder; the log goes
to /data/preprocess/preprocess.log. Only the map and the frozen code and models are used.

Writes under <preprocess>/low_alt/ (whole-map tiling):

    pyramid/*.tif          shrunk copies of the map (x2 ... x64)                       mapprep/q00_pyramid.py
    samf/tiles/L*.npz      tile bank + SAMF embeddings, 8 levels (160 m ... 1.81 km)   mapprep/q02_tiles.py --whole-map
    cfga/tiles/L*.npz      the same tiles embedded with Config A                        mapprep/q02_tiles.py --whole-map
    whiten/*.npz           PCA whitening from the two banks (levels with >= 3000 tiles)   mapprep/learn_whiten.py
    circle/                both banks as flat whitened rows, read per frame inside the search circle   circle.py (2.5.0)
    ladder/                the CFOG rerank's map ladder: grey levels (+ precomputed CFOG levels)   ladder.py (1.2.0)
    B/                     B's tile indexes idx_d1/, idx_cfga/ (+ whitening), with B's back-end on   b_index.py (2.4.0)
    B/idx_*/circle/        the same indexes whitened, flat per size, read per frame by B's worker   b_index.export_circle (2.5.0)
    map_manifest.json      what was built, sizes, seconds, versions

Deterministic (fixed seeds, sorted scan, no network). A re-run resumes: finished pyramid copies and tile
levels are skipped. Every step needs CUDA (the tile steps run with --gpu-prep on and refuse to start without it).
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


def _constants():
    """Return constants.json."""
    with open(os.path.join(HERE, "constants.json")) as fh:
        return json.load(fh)


def _speed():
    """Return speed.json (ladder.speed)."""
    from .ladder import speed
    return speed()


def env_for(out_dir):
    """Return the environment of a mapprep step writing to out_dir: inherited GEOLOC_*, SAMF_* and NETVLAD_* variables
    are replaced by the resolved folders and fixed settings."""
    e = {k: v for k, v in os.environ.items() if not k.startswith(("GEOLOC_", "SAMF_", "NETVLAD_"))}
    e.update({
        "SAMF_EVAL_MAP_DIR": config.MAP, "SAMF_EVAL_MODELS": os.path.join(config.MODELS, "samf"),
        "TORCH_HOME": os.path.join(config.MODELS, "torch"), "GEOLOC_CONFIGA_CKPT": os.path.join(config.MODELS, "configA", "ckpt_best.pth"),
        "GEOLOC_TAD": "off", "GEOLOC_PYR_X2": "1", "SAMF_EVAL_N_LEVELS": "8",   # 3.2.0: 160 ... 1810 m (b_index.MAX_SIZE_M)
        "SAMF_EVAL_PYRAMID_DIR": os.path.join(PRE, "pyramid"), "SAMF_EVAL_OUT": out_dir,
        "GEOLOC_SAMF_BATCH": "64", "GEOLOC_CONFIGA_BATCH": "128", "GEOLOC_GPU_PREP_MAX_PX": "100000000",
        "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "GEOLOC_PYR_COMPRESS": str(_speed().get("pyramid_compress", "deflate"))})
    # The resolved folder overrides are passed on so that the children's low_alt.config names the same folders;
    # every other GEOLOC_* switch stays removed.
    e.update({"GEOLOC_MAP_DIR": config.MAP, "GEOLOC_MODELS_DIR": config.MODELS_ROOT, "GEOLOC_PREPROCESS_DIR": config.PREPROCESS_ROOT})
    if _samf_impl() == "d1":                      # 2.0.0: build banks and whitening with the SAMF variant serve loads.
        e["GEOLOC_SAMF_IMPL"] = "d1"
    return e


def _f2_settings():
    """Return the F'' settings (f2.settings)."""
    from .f2 import settings
    return settings()


def _samf_impl():
    """Return the SAMF variant serve loads: "d1" or "paper"."""
    return "d1" if _f2_settings()["samf"] == "d1" else "paper"


def step(label, cmd, out_dir, log, log_path):
    """Run one mapprep script with env_for(out_dir), appending its output to log_path; return the elapsed seconds.

    Raises RuntimeError on a non-zero exit code."""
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
    """Return the total size in bytes of the files under d (0 if d does not exist)."""
    return sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(d) for f in fs) if os.path.isdir(d) else 0


def run(log, log_path):
    """Run all steps in order and return the manifest dict; a failure raises, since later steps need its output."""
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
    from . import circle                                   # 2.5.0: whitened banks as flat rows for per-frame circle reads.
    secs["circle_d"] = circle.export_d(PRE, _constants(), log)
    ladder_info = _ladder(maps, log, secs)
    b_info = None
    if (_f2_settings().get("b") or {}).get("on"):          # 2.4.0: B's indexes (run_f2.sh's B preprocessing); serve checks them.
        from . import b_index
        t0 = time.time()
        b_info = b_index.build(maps, config.MODELS, log, log_path)
        b_info = dict(subdir=b_index.SUBDIR, sizes=b_info["sizes"], bytes=b_info["bytes"], overviews=b_info["overviews"])
        secs["b_index"] = time.time() - t0
        t0 = time.time()
        b_index.export_circle(config.MODELS, log, log_path)
        secs["circle_b"] = time.time() - t0
    else:
        log("[low_alt B] not built (B's back-end is off: f2.json b.on / GEOLOC_LOW_B / legacy mode)")
    sizes = {d: folder_bytes(os.path.join(PRE, d)) for d in ("pyramid", "samf", "cfga", "whiten", "circle", "ladder", "B")}
    man = dict(finished=time.strftime("%Y-%m-%d %H:%M:%S"), map_files=[os.path.relpath(m, config.MAP) for m in maps],
               seconds=secs, bytes=sizes, total_bytes=sum(sizes.values()), levels=len(os.listdir(os.path.join(PRE, "samf", "tiles"))),
               ladder=ladder_info, b=b_info, retrieval=dict(samf=_samf_impl()), versions=versions())
    with open(os.path.join(PRE, "map_manifest.json"), "w") as fh:
        json.dump(man, fh, indent=1)
    log(f"low_alt preprocess done: {man['total_bytes'] / 2**30:.2f} GB, {sum(secs.values()) / 60:.1f} min")
    return man


def _ladder(maps, log, secs):
    """Build <preprocess>/low_alt/ladder/ (ladder.build) from the map and its pyramid; return a summary for map_manifest.json,
    or None. Not fatal: on any failure the ladder folder is removed (serve then reads the map) and the run continues."""
    t0 = time.time()
    from . import ladder as LD
    out = None
    try:
        c = _constants()
        if not LD.settings(c)["build"]:
            log("[low_alt ladder] not built (speed.json ladder.build is empty)")
            return None
        srcs = S.open_maps(maps, config.MAP, os.path.join(PRE, "pyramid"))
        man = LD.build(srcs, os.path.join(PRE, LD.SUBDIR), log, c)
        out = dict(levels=len(man["levels"]), bytes=man["total_bytes"], cfog_levels=sum(1 for m in man["levels"].values()
                                                                                        if "cfog" in m))
    except Exception as e:  # noqa: BLE001
        import shutil
        import traceback
        shutil.rmtree(os.path.join(PRE, LD.SUBDIR), ignore_errors=True)        # No half-built levels remain on disk.
        log(f"[low_alt ladder] WARNING: failed ({type(e).__name__}: {e}); serve reads the map as before\n"
            f"{traceback.format_exc()}")
    secs["ladder"] = time.time() - t0
    return out
