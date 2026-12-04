"""High-altitude pipeline for altitude_router.py: thin adapter over high_alt.runner.serve.

The router calls load() once before READY, then localize_one(image_path, meta, state) per row, which returns
(lat, lon, confidence) or None (no_match). Env GEOLOC_MAP_DIR / GEOLOC_PREPROCESS_DIR / GEOLOC_MODELS_DIR override
/data/map, /data/preprocess, /data/models for local tests.

A start-up failure is logged to stderr and turns this pipeline into no_match for every frame (state None) rather than
killing the serve process before READY; the low-altitude pipeline keeps answering its frames.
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
