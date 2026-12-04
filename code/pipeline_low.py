"""Low-altitude pipeline for altitude_router.py: thin adapter over low_alt.locate.Localizer.

Version 1.0.0 (2026-12-04)  (= low_alt 1.0.0, p1_pipeline aquibvishesh @ 4f7a57d ported to the Jetson)
Target: Jetson Orin NX, JetPack 6.x / L4T R36.4, Python 3.10.12, torch 2.8.0 (Jetson build, CUDA 12.6), numpy 1.26.4,
OpenCV 4.10.0.84, rasterio 1.4.4 (pins: ../Dockerfile and ../requirements.txt). Standard library only at import time.

The router imports this module from /data/code and calls
    load() -> state                                     once, before READY
    localize_one(image_path, meta, state)               per row: (lat, lon, confidence) or None (no_match)
Folders: low_alt/config.py (GEOLOC_MAP_DIR, GEOLOC_MODELS_DIR, GEOLOC_PREPROCESS_DIR override /data/map, /data/models,
/data/preprocess for local tests; this pipeline reads <models>/low_alt/, <models>/dem/ and <preprocess>/low_alt/).

What it feeds the Localizer is exactly what the source's code/run fed it: the row through io.parse_row's conversions
(_parse_row below: every numeric column to float, a blank or unparseable one to None, a missing required column raises,
which the serve loop answers as no_match) and the image path the router passes (= /data/dataset/images/<filename>).

Same rules as the source's code/run, kept here because code/run is shared with high_alt:
- nothing heavy is imported at module import (torch, cv2 and low_alt.locate are imported inside load()), so READY is
  reached even when a dependency is missing;
- a start-up failure (no map, no tile banks, missing weights or packages, ...) is logged with its traceback to stderr and
  turns this pipeline into no_match for every frame (state None) instead of ending the serve process;
- whatever the pipeline or a library prints to stdout goes to stderr (the source redirected stdout for the whole run;
  here only while this pipeline runs, so the protocol channel only ever carries READY / RESULT lines).

Shared process with high_alt: Localizer.load() sets os.environ keys that only low_alt reads (GEOLOC_PREP*, GEOLOC_CONFIGA_CKPT,
SAMF_MATCHER_*, TORCH_HOME, HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE as defaults) and puts the vendored folders on sys.path
(top-level `model`, `src`, `tirpp`, `thermal_prep`, `dem_block`, `ppt`, `newprep_nadir`); high_alt imports only absolute
`high_alt.*` names and none of those variables (checked: grep of os.environ / imports under high_alt/), so neither side
changes the other. No global torch thread, cuDNN or grad setting is changed on this path (GEOLOC_TAD=off: load_tad's
set_grad_enabled(False) is never reached).
"""
import contextlib
import sys
import time
import traceback

__version__ = "1.0.0"


def _log(msg):
    print(f"[low_alt] {msg}", file=sys.stderr, flush=True)


def load():
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import low_alt
            from low_alt import locate
            _log(f"versions {low_alt.versions()}")
            return locate.Localizer().load()
    except Exception as e:  # noqa: BLE001
        print(f"[low_alt] LOAD FAILED, every low-altitude frame answers no_match: {type(e).__name__}: {e}\n"
              f"{traceback.format_exc()}", file=sys.stderr, flush=True)
        return None


def _parse_row(meta):
    """low_alt.io.parse_row on the dict of strings the router passes (the router builds it from the line exactly as
    parse_row does: dict(zip(header, csv row)))."""
    from low_alt import io
    meta = dict(meta)
    for key in io.NUMERIC:
        if key in meta:
            try:
                meta[key] = float(meta[key])
            except (TypeError, ValueError):
                meta[key] = None
    missing = [k for k in io.REQUIRED if meta.get(k) is None]
    if missing:
        raise ValueError(f"row is missing required columns: {missing}")
    return meta


def localize_one(image_path, meta, state):
    if state is None:
        return None
    t0 = time.monotonic()
    name = meta.get("filename", image_path)
    with contextlib.redirect_stdout(sys.stderr):
        fix = state.localize_one(image_path, _parse_row(meta))
    secs = time.monotonic() - t0
    reason = (getattr(state, "last", None) or {}).get("reason", "rule declined" if fix is None else "")
    _log(f"{name}: {'match p=%.3f' % fix.confidence if fix is not None else 'no_match (' + reason + ')'} in {secs:.1f} s"
         + ("  OVER BUDGET (> 30 s counts as no_match)" if secs > 30.0 else ""))
    return None if fix is None else (fix.lat, fix.lon, fix.confidence)
