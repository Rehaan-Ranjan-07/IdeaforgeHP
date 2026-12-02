"""The low-altitude pipeline (alt < 1000 m): one frame in, one answer out, nothing carried from one frame to the next.

    square search (SAMF + Config A, whitened) -> multi-crop vote -> CFOG rerank -> MINIMA-ELoFTR on the top 10 -> frozen R2na_x3 rule

Files: locate.py (the Localizer), cfog.py, multicrop.py, rule.py, matchers/ (minima_eloftr only), constants.json (every constant),
rule/frozen_R2na_x3.json (the frozen answer rule; never edited).

code/run reaches this through common.pipelines, which calls load() once, before READY. load() raises when anything is missing (weights,
map, preprocessing artefacts, a library); common.pipelines then registers this band as unavailable and its rows answer no_match, while
the other band is unaffected. cv2, numpy and torch are only imported inside load(), so importing this package never needs them.
"""


def load():
    """Load every model and index. Returns the Localizer, whose localize_one(image_path, meta) -> Fix | None answers one frame.

    The preprocessing environment switches (constants.json["prep"]) are set inside Localizer.load before uav_prep.prep_v2 is imported:
    prep_v2 reads them once, at import time, so nothing else may import it first.
    """
    from pipelines.low_alt.locate import Localizer
    return Localizer().load()
