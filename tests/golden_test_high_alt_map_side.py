"""The coarse search's map side prepared ahead (Locator.prepare_coarse / area.bands_map_side) gives the SAME candidates as the coarse search working
it out itself. Needs torch, so it is marked `gpu` and is never part of the CI suite; it runs on the CPU when there is no GPU (the code is the same,
only the device differs). In the image, which has no pytest:  python3 tests/golden_test_high_alt_map_side.py

Named golden_test_*.py so that `python -m unittest discover tests` (stdlib only) does not import it.
"""
import sys
from dataclasses import replace
from pathlib import Path

try:
    import pytest
    pytestmark = pytest.mark.gpu
except ImportError:                                   # the serving image: run as a script
    pytest = None

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

RADIUS, MAX_PX, MAX_OFF = 220.0, 5000, 60.0
SIDE = dict(max_bands=4, min_height_m=20.0, smooth_frac=0.5, band_px=4.0, pool=2, pool_sigma=3.0)


def _scene(pitch=3.0):
    import cv2
    import numpy as np
    from pipelines.high_alt.ppt.photo.camera import Camera
    from pipelines.high_alt.ppt.photo.geometry import R_BC_PS, FixedMountAdapter
    from pipelines.high_alt.ppt.search.pipeline import Frame
    rng = np.random.default_rng(7)
    tex = cv2.GaussianBlur(rng.random((2048, 2048)).astype(np.float32), (0, 0), 2.0)
    tex = np.clip(1 + (tex - tex.min()) / (tex.max() - tex.min()) * 250, 1, 255).astype(np.uint8)       # a map at 1 m per pixel, centre = (0, 0)

    def sampler(win):
        n, e = win.grid_ne()
        mx, my = (e + 1024).astype(np.float32), (1024 - n).astype(np.float32)
        img = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderValue=0)
        return img, (mx >= 0) & (mx <= 2047) & (my >= 0) & (my <= 2047)

    def height_fn(ne):                                 # sloping ground: several height bands
        ne = np.asarray(ne, float).reshape(-1, 2)
        return 300.0 - 0.12 * ne[:, 0] + 0.05 * ne[:, 1]

    img = (1 + rng.integers(0, 60000, (256, 320))).astype(np.uint16)
    cam = Camera(320, 256, 200.0, 200.0, 160.0, 128.0, (-0.2, 0.05, 0.0, 0.0, 0.0))
    return Frame(img, cam, (20.0, pitch, -2.0), 300.0, FixedMountAdapter(R_BC_PS)), sampler, height_fn


def _same(a, b):
    assert len(a) == len(b) and len(a) >= 2, (len(a), len(b))
    for x, y in zip(a, b):
        assert x == y, (x, y)                          # bit for bit: position, score, turn, height band


def check_prepared_map_side_gives_the_same_candidates(flags):
    if pytest is not None:
        pytest.importorskip("torch")
    import numpy as np
    from pipelines.high_alt.ppt import fast
    from pipelines.high_alt.ppt.search import area
    fast.set_flags(flags)
    try:
        frame, sampler, hfn = _scene()
        start = np.array([15.0, -25.0])
        rot = area.AREA_COARSE_ROTATIONS
        args = (sampler, start, RADIUS, MAX_PX, rot, 4, MAX_OFF, hfn, *SIDE.values())
        plain, info0 = area._coarse_search_bands(frame, *args)
        assert info0["map_side_prepared"] is False
        # the map side from a BLANK frame of the same size (what serving has while the pixels are still being pre-processed)
        blank = replace(frame, img=np.zeros_like(frame.img))
        pre = area.bands_map_side(blank, sampler, start, RADIUS, MAX_PX, MAX_OFF, hfn, *SIDE.values())
        ahead, info1 = area._coarse_search_bands(frame, *args, pre=pre)
        assert info1["map_side_prepared"] is True and "spec" not in pre
        _same(plain, ahead)
        assert info0["bands_h"] == info1["bands_h"] and info0["window_px"] == info1["window_px"] and info0["pool"] == info1["pool"]
        # a map side prepared for another geometry is never used: dropped, and the search works its own out
        other = area.bands_map_side(replace(blank, att=(20.0, 9.0, -2.0)), sampler, start, RADIUS, MAX_PX, MAX_OFF, hfn, *SIDE.values())
        again, info2 = area._coarse_search_bands(frame, *args, pre=other)
        assert info2["map_side_prepared"] is False and other == {}
        _same(plain, again)
    finally:
        fast.set_flags("none")


def test_prepared_map_side_same_candidates_fast_all():
    check_prepared_map_side_gives_the_same_candidates("all")


def test_prepared_map_side_same_candidates_fast_none():
    check_prepared_map_side_gives_the_same_candidates("none")


if __name__ == "__main__":
    test_prepared_map_side_same_candidates_fast_all()
    test_prepared_map_side_same_candidates_fast_none()
    print("OK: a map side prepared ahead gives the same coarse candidates (fast all, fast none)")
