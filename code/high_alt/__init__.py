"""High-altitude pipeline (frames at or above the altitude_router.py split), ported from code_v7_fast.

Version 7.0.0 (2026-12-04)
Target: Jetson Orin NX, JetPack 6.x / L4T R36.4, Python 3.10, torch 2.8.0, numpy 1.26.4, OpenCV 4.10.0.84,
scipy 1.15.3, rasterio 1.4.4, pyproj 3.7.1 (pins: ../../Dockerfile and ../../requirements.txt).

Components (each has its own __version__; any component change also bumps this pipeline version):
    common/      shared helpers: device choice, problem-statement scoring, speed-flag switches (fast.py)
    map_prep/    1) MAP PREPROCESSING, once per map: /data/map -> /data/preprocess (code/preprocess runs it);
                    also the map / DEM readers the runner uses
    image_proc/  2) IMAGE PROCESSING, once per frame: Restormer -> MaDCoW -> Wallis, camera model, flattening
    runner/      3) RUN: localisation (coarse whole-area search, precise check, height sweep, tile vote) and the
                    serve adapter (runner/serve.py: load() once, localize_one() per metadata row)

Versioning (MAJOR.MINOR.PATCH), history in CHANGELOG.md:
    MAJOR  an algorithm change that changes answers on purpose (as code_v6 -> code_v7)
    MINOR  a new option that is off by default, or a speed-up with unchanged answers
    PATCH  a bug fix, Jetson compatibility fix or documentation, answers unchanged
map_prep.FORMAT_VERSION is the format of the files in /data/preprocess; serve refuses a mismatch.
"""
__version__ = "7.0.0"


def versions():
    """Pipeline and component versions, for start-up logs and the preprocess manifest."""
    from high_alt import common, image_proc, map_prep, runner
    return {
        "high_alt": __version__,
        "common": common.__version__,
        "map_prep": map_prep.__version__,
        "map_prep.FORMAT_VERSION": map_prep.FORMAT_VERSION,
        "image_proc": image_proc.__version__,
        "runner": runner.__version__,
    }
