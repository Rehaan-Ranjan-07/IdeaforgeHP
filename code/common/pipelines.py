"""Registry of the altitude pipelines, loaded once at start-up (before READY).

    pipelines.low_alt   alt <  config.ALT_SPLIT_M   (this is the first pipeline; config.LOW_ALT_PIPELINE = "low_alt_blocks" serves
                                                     pipelines.low_alt_blocks for this band instead)
    pipelines.high_alt  alt >= config.ALT_SPLIT_M   (a band whose pipeline fails to load answers no_match)

Each module exposes `load()`, which loads its models and data and returns an object with

    localize_one(image_path, meta) -> Fix | None      (Fix has .lat .lon .confidence)

A pipeline that is missing or fails to load is logged to stderr and registered as None: that band then answers no_match, and the
other band is not affected. Nothing is kept between images by this module.
"""
import importlib
import sys

from common import config

BANDS = {"low": f"pipelines.{config.LOW_ALT_PIPELINE}", "high": "pipelines.high_alt"}


def _log(msg):
    print(msg, file=sys.stderr, flush=True)


def load_pipelines(import_module=importlib.import_module):
    """{"low": pipeline or None, "high": pipeline or None}. Never raises. `import_module` is a seam for the tests."""
    out = {}
    for band, modname in BANDS.items():
        try:
            out[band] = import_module(modname).load()
        except Exception as exc:                       # noqa: BLE001  (ImportError for a pipeline not there yet, or any load failure)
            _log(f"pipeline {modname} not available, {band}-altitude rows will answer no_match: {exc!r}")
            out[band] = None
    return out
