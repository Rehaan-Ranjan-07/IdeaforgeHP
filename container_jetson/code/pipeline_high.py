"""High-altitude pipeline for altitude_router.py: thin adapter over high_alt.runner.serve.

Version 7.0.0 (2026-12-04)  (= high_alt 7.0.0, code_v7_fast ported to the Jetson)
Target: Jetson Orin NX, JetPack 6.x / L4T R36.4, Python 3.10.12, torch 2.8.0 (Jetson build, CUDA 12.6), numpy 1.26.4,
OpenCV 4.10.0.84, scipy 1.15.3, rasterio 1.4.4, pyproj 3.7.1 (pins: ../Dockerfile and ../requirements.txt). No pandas.

The router imports this module from /data/code and calls
    load() -> state                                     once, before READY
    localize_one(image_path, meta, state)               per row: (lat, lon, confidence) or None (no_match)
Folders, settings and the warm-up: see high_alt/runner/serve.py (env GEOLOC_MAP_DIR, GEOLOC_PREPROCESS_DIR,
GEOLOC_MODELS_DIR override /data/map, /data/preprocess, /data/models for local tests).

A start-up failure of this pipeline (no usable map, unreadable weights, ...) is logged with its traceback to stderr and
turns this pipeline into no_match for every frame (state None) instead of ending the serve process before READY: a
failed start-up would be retried by the harness and, after three, every image would count as no_match anyway, and the
low-altitude pipeline keeps answering its frames.
"""
import sys
import traceback

from high_alt.runner import serve

__version__ = "7.0.0"


def load():
    try:
        return serve.load()
    except Exception as e:  # noqa: BLE001
        print(f"[high_alt] LOAD FAILED, every high-altitude frame answers no_match: {type(e).__name__}: {e}\n"
              f"{traceback.format_exc()}", file=sys.stderr, flush=True)
        return None


def localize_one(image_path, meta, state):
    if state is None:
        return None
    return serve.localize_one(image_path, meta, state)
