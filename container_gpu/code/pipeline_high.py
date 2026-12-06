"""Adapt the high-altitude pipeline (high_alt.runner.serve) to the interface of altitude_router.py.

The router calls load() once before READY, then localize_one(image_path, meta, state) for each row, which
returns (lat, lon, confidence) or None (no_match). For local tests, the environment variables GEOLOC_MAP_DIR,
GEOLOC_PREPROCESS_DIR and GEOLOC_MODELS_DIR override /data/map, /data/preprocess and /data/models.

A start-up failure is logged to stderr and makes this pipeline answer no_match for every frame (state None)
instead of stopping the serve process before READY, so the low-altitude pipeline keeps answering its frames.
"""
import sys
import traceback

from high_alt.runner import serve

__version__ = "7.0.0"


def load():
    """Load the serve state; return None, after logging the traceback, if loading fails."""
    try:
        return serve.load()
    except Exception as e:  # noqa: BLE001
        print(f"[high_alt] LOAD FAILED, every high-altitude frame answers no_match: {type(e).__name__}: {e}\n"
              f"{traceback.format_exc()}", file=sys.stderr, flush=True)
        return None


def localize_one(image_path, meta, state):
    """Return (lat, lon, confidence) for one frame, or None (no_match); always None when load() failed."""
    if state is None:
        return None
    return serve.localize_one(image_path, meta, state)
