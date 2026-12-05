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
    speed.json         1.2.0 speed settings (pyramid compression, map ladder build / use), apart from the frozen constants
    ladder.py          1.2.0 precomputed map ladder of the CFOG rerank (built in preprocessing, memory-mapped crops at serve)
    retriever.py, samf_d1_embed.py, third_party/samf_d1/   1.3.0 SAMF-D1 retriever instead of SAMF (speed.json retriever, off)
    e2.py              1.3.0 E2 (more matcher candidates at low altitude) and the matcher call-saving knobs (speed.json e2, off)

Nothing here may import a GPU library at module import time: code/run must reach READY even when a
heavy dependency is missing, so cv2/torch imports live inside functions.
"""
__version__ = "1.3.0"
SOURCE = "p1_pipeline (aquibvishesh @ 4f7a57d)"

__all__ = ["camera", "cfog", "config", "io", "multicrop", "prep_v2", "uav_query", "samf_embed", "sat_tiles"]


def versions():
    """Pipeline version and source commit, for start-up logs and the preprocess manifest."""
    return {"low_alt": __version__, "source": SOURCE}
