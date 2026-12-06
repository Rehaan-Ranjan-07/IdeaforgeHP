"""Low-altitude pipeline (frames below the altitude_router.py split), ported from p1_pipeline.

Entry points: code/pipeline_low.py (load() once before READY, localize_one() per row) and code/preprocess
(runs mapprep/ after high_alt). This package owns the method.

Modules:
    locate.py          per-frame Localizer: prep -> SAMF + Config A retrieval (whitened) -> multi-crop vote ->
                       CFOG rerank -> MINIMA-ELoFTR check (X3) -> frozen R2na_x3 answer rule
    madcow_np.py, lbfgs_np.py, torch_numerics.py   torch-free MaDCoW for prep_v2 (copies of high_alt/image_proc/tirpp/)
    sat_tiles.py, gpu_prep.py   tile cutting / GPU tile prep for preprocessing
    config.py          folders (/data/... with GEOLOC_*_DIR overrides)
    constants.json, rule/frozen_R2na_x3.json   frozen constants and answer rule
    mapprep/           map preprocessing scripts run by code/preprocess
    third_party/       vendored code, verbatim
    b_client.py, third_party/b_backend/   2.1.0 B's back-end as a worker process (B's own packages, unchanged) + E0 in f2.py
    f2.py, f2.json     2.0.0 F'' settings (GEOLOC_LOW_MODE=legacy restores 1.x), reach NMS, X4 pose with BIC accept
    assets.py          2.3.0 serve start-up check of the map artefacts (serve never builds them)
    b_index.py         2.4.0 B's tile indexes: built by code/preprocess (run_f2.sh's B steps, B's own code), checked at serve
    confidence.py      2.2.0 a-contrario confidence of an answer (final/confidence.py, verbatim); places from f2.x3_conf_places
    speed.json         1.2.0 speed settings (pyramid compression, map ladder build / use), apart from the frozen constants
    ladder.py          1.2.0 precomputed map ladder of the CFOG rerank (built in preprocessing, memory-mapped crops at serve)
    circle.py          2.5.0 per-frame search circle: whitened banks as flat .npy, read per frame (B: third_party/b_backend/circle_index.py)

Nothing here may import a GPU library at module import time: code/run must reach READY even when a
heavy dependency is missing, so cv2/torch imports live inside functions.
"""
__version__ = "3.1.0"
SOURCE = "p1_pipeline (P1 @ 4f7a57d) + F'' (final_low_jet, 6 Dec 2026): D, B back-end, E0, Wallis -> CLAHE frame, confidence"

__all__ = ["camera", "cfog", "config", "io", "multicrop", "prep_v2", "uav_query", "samf_embed", "sat_tiles"]


def versions():
    """Pipeline version and source commit, for start-up logs and the preprocess manifest."""
    return {"low_alt": __version__, "source": SOURCE}
