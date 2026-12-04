"""Low-altitude pipeline (frames below the altitude_router.py split), ported from p1_pipeline.

Version 1.0.0 (2026-12-04)
Source: IdeaforgeHP p1_pipeline, branch aquibvishesh @ 4f7a57d (code/geoloc/ = this package; it called itself "unified, all
altitudes"; validated on Python 3.11, numpy 1.26.4, opencv-contrib-python-headless 4.10.0.84, torch 2.8.0+cu126).
Target: Jetson Orin NX, JetPack 6.x / L4T R36.4, Python 3.10.12, torch 2.8.0 + torchvision 0.23.0 (Jetson wheels, CUDA
12.6), numpy 1.26.4, opencv-contrib-python-headless 4.10.0.84, rasterio 1.4.4, scipy 1.15.3, pyproj 3.7.1 (pins:
../../Dockerfile and ../../requirements.txt). Same algorithm, thresholds, constants and numerics as the source.

Entry points: code/pipeline_low.py (load() once before READY, localize_one() per metadata row, called by
code/altitude_router.py) and code/preprocess (runs the mapprep/ steps after high_alt). Both are thin: they own the protocol,
this package owns the method.

Components (one version for the whole package; module layout kept from the source):
    locate.py          the per-frame Localizer: prep -> SAMF + Config A retrieval (whitened) -> multi-crop vote -> CFOG
                       rerank -> MINIMA-ELoFTR check (X3) -> frozen R2na_x3 answer rule
    prep_v2.py, uav_query.py, serve_support.py, multicrop.py, cfog.py, rule.py, whiten.py, io.py, camera.py
    samf_embed.py, configa_dinov2_embed.py, retrieval_model.py, matchers/ (minima_eloftr)
    sat_tiles.py, gpu_prep.py   tile cutting / GPU tile prep for preprocessing
    config.py          folders (/data/... with GEOLOC_*_DIR overrides; <models>/low_alt, <preprocess>/low_alt, <models>/dem)
    constants.json     every frozen constant; rule/frozen_R2na_x3.json the answer rule (both byte-identical to the source)
    mapprep/           map preprocessing scripts code/preprocess runs as subprocesses (pyramid, tiles, whitening)
    third_party/       vendored code, verbatim (third_party/VENDORED.md)
    docs/              the source's declarations, platform differences, preprocessing notes, licences

Versioning (MAJOR.MINOR.PATCH), history in CHANGELOG.md:
    MAJOR  an algorithm, constant or answer-rule change that changes answers on purpose
    MINOR  a new option that is off by default, or a speed-up with unchanged answers
    PATCH  a bug fix, Jetson compatibility fix or documentation, answers unchanged
Every non-vendored module carries a header line with the version it last changed in.

Nothing here may import a GPU library at module import time. code/run
must reach its READY line even when a heavy dependency is missing, so
cv2/torch imports live inside the functions that need them.
"""
__version__ = "1.0.0"
SOURCE = "p1_pipeline (aquibvishesh @ 4f7a57d)"

__all__ = ["camera", "cfog", "config", "io", "multicrop", "prep_v2", "uav_query", "samf_embed", "sat_tiles"]


def versions():
    """Pipeline version and source commit, for start-up logs and the preprocess manifest."""
    return {"low_alt": __version__, "source": SOURCE}
