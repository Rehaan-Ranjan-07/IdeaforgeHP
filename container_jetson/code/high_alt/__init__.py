"""High-altitude pipeline (frames at or above the altitude_router.py split), ported from code_v7_fast.

Target: Jetson Orin NX, JetPack 6.x / L4T R36.4, Python 3.10; pins in ../../Dockerfile and ../../requirements.txt.
map_prep.FORMAT_VERSION is the on-disk format of /data/preprocess; serve refuses a mismatch.
"""
__version__ = "10.0.0"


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
