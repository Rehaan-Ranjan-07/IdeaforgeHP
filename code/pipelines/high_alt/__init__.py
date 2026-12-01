"""The high-altitude pipeline (alt >= 500 m): one frame in, one answer out, nothing carried from one frame to the next.

    Restormer -> MaDCoW + Wallis (mapped back to the raw grid) -> flatten with the row's own camera and the DEM-gated height -> CFOG (Sobel 3) FFT search over
    the +-5 km square -> precise check, +-8 sigma re-check, refinement -> height sweep -> 3 x 3 tile vote (answer iff >= 4 of 9) -> fallback on coarse ranks 2..4

Files: localizer.py (the Localizer), timed.py (the 30 s guard), constants.json (every setting), ppt/ (the source package's core, moved; see docs/high_alt).

code/run reaches this through common.pipelines, which calls load() once, before READY. load() raises when anything is missing (weights, map preparation, a
library); common.pipelines then registers this band as unavailable and its rows answer no_match, while the other band is unaffected. cv2, numpy and torch are
only imported inside load(), so importing this package never needs them.
"""


def load():
    """Load the map, the weights and the DEM. Returns the Localizer, whose localize_one(image_path, meta) -> Fix | None answers one frame."""
    from pipelines.high_alt.localizer import Localizer
    return Localizer().load()
