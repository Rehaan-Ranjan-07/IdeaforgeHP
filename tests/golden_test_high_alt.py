"""Golden (characterisation) tests of the high-altitude code: the same seeded inputs as when tests/golden/highalt/*.json were produced from the
ORIGINAL high-altitude source package go through the code in this repository (pipelines.high_alt) and must give the same answers. CPU only: numpy,
OpenCV, scipy, pyproj and rasterio (pinned in requirements-ci.txt), no torch, no weights, no GPU, no real map or frames.

If one of these fails, the BEHAVIOUR of the code changed. Fix the code, or, when the change is intended, justify it in the PR and run
scripts/update_golden.py (see tests/golden/highalt/README.md).

Also here: the per-image rule on the real code (the same frames in another order give the same answers; a failing frame leaves nothing behind).

Named golden_test_*.py so that `python -m unittest discover tests` (stdlib only, run by the guidelines workflow) does not import it.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

for _lib in ("scipy", "pyproj", "rasterio"):
    pytest.importorskip(_lib)

import goldenlib as G  # noqa: E402
import goldenlib_high as H  # noqa: E402

AREAS = sorted(H.CASES)
CONSTANTS = json.loads((H.CODE / "pipelines" / "high_alt" / "constants.json").read_text())


@pytest.fixture(scope="module")
def mods():
    return H.load_mods()


@pytest.fixture(autouse=True)
def clean_package_state(mods):
    """Every test starts and ends with the package's module state at its defaults (the tests change it on purpose, inside the code under test)."""
    mods.fast.set_flags("none")
    mods.dense.reset_edge()
    yield
    mods.fast.set_flags("none")
    mods.dense.reset_edge()


@pytest.mark.parametrize("area", AREAS)
def test_matches_golden(area, mods):
    expected = json.loads((H.HIGH / f"{area}.json").read_text(encoding="utf-8"))
    bad = H.compare(area, H.CASES[area](mods), expected)
    assert not bad, f"{area}: behaviour differs from tests/golden/highalt/{area}.json:\n" + "\n".join(bad)


def test_every_golden_file_has_a_case():
    assert sorted(p.stem for p in H.HIGH.glob("*.json")) == AREAS


def test_goldens_are_small():
    sizes = [p.stat().st_size for p in H.HIGH.iterdir()]
    assert sum(sizes) < 2 * 1024 * 1024
    assert max(sizes) < 1024 * 1024


# ------------------------------------------------------------------------------------------------ what the Locator goldens pin (read straight off the golden)
def _golden(area):
    return json.loads((H.HIGH / f"{area}.json").read_text(encoding="utf-8"))


def test_the_fixed_windows_are_in_the_goldens():
    """re-check +-250 m, precise check +-60 m (also the height sweep's), tile window +-250 m: the golden of the whole run holds them as metres, so
    it cannot silently drift to other numbers."""
    run = _golden("locate_plain")["run"]
    seen = {w[1] for w in run["windows"] if w[0] != "tile_window"}
    assert 60.0 in seen and 250.0 in seen
    tile = [w[1] for w in run["windows"] if w[0] == "tile_window"]
    assert tile and all(t == 250.0 for t in tile)
    assert _golden("constants")["tiles"] == dict(TILE_GRID=3, TILE_FRAC=0.45, TILE_SEARCH_M=250.0, TILE_TOL_SIGMA=2.0)


def test_the_tile_vote_decides_the_answer_at_four_ninths(mods):
    """The golden runs end at 'ok' with every tile agreeing, and at "refused" with no tile agreeing (under 4/9): the bar is the one the code has."""
    assert _golden("locate_plain")["run"]["status"] == "ok"
    refused = _golden("locate_no_match")["run"]
    assert refused["status"] == "refused" and refused["pos"] is None and refused["tile_cons"] < 4 / 9
    assert mods.reject.refuse(3 / 7, "tile") and not mods.reject.refuse(4 / 9, "tile")


# ------------------------------------------------------------------------------------------------ per-image rule on the real code
def _localizer(mods, sc, tmp):
    """The Localizer as load() builds it (constants.json), around a real Locator on the synthetic map; no DEM, no preprocessing."""
    from pipelines.high_alt.localizer import Localizer
    loc = Localizer()
    loc.c = CONSTANTS
    loc.pre = None
    loc.loc = H.make_locator(mods, sc)
    return loc


def _png(path, img):
    assert cv2.imwrite(str(path), img)
    return str(path)


@pytest.fixture(scope="module")
def frames(mods, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("frames")
    plain = H._scene(mods, "plain")
    other = H._scene(mods, "other_spot", true_ne=(-200.0, 150.0), render_seed=1)
    flat = np.full((256, 320), 30000, np.uint16)
    meta = dict(plain["meta"], lat_gtruth=1.0, lon_gtruth=2.0)
    return plain, [("A", _png(tmp / "a.png", plain["img"]), meta), ("B", _png(tmp / "b.png", other["img"]), dict(other["meta"])),
                   ("C", _png(tmp / "c.png", flat), dict(plain["meta"]))]


def _fix(f):
    return None if f is None else (f.lat, f.lon, f.confidence)


def test_the_same_frames_in_another_order_give_the_same_answers(mods, frames):
    """Per-image rule: an answer does not depend on what came before it. Three frames (an answered one, a second answered one, a refused one) go
    through the Localizer in two orders; every frame gets the same answer both times, and the first one is the one of the golden run."""
    plain, fr = frames
    loc = _localizer(mods, plain, None)
    with H._flags(mods, "all"):
        got = {}
        for order in ("ABC", "CBA"):
            for name in order:
                _, path, meta = next(f for f in fr if f[0] == name)
                answer = _fix(loc.localize_one(path, meta, max_seconds=1e9))
                got.setdefault(name, []).append(answer)
    for name, answers in got.items():
        assert all(a == answers[0] for a in answers), f"frame {name} answered differently depending on the order: {answers}"
    assert got["A"][0] is not None and got["B"][0] is not None and got["C"][0] is None
    golden = _golden("locate_plain")["run"]
    pos = H.metres(plain, got["A"][0][0], got["A"][0][1])
    assert pos == pytest.approx(golden["pos"], abs=H.LOCATE_ATOL)
    assert got["A"][0][2] == pytest.approx(golden["tile_cons"], abs=1e-9)


def test_a_failing_frame_leaves_no_state_behind(mods, frames, tmp_path):
    """An unreadable file answers None (never an exception); the next frame is not affected."""
    plain, fr = frames
    loc = _localizer(mods, plain, tmp_path)
    assert loc.localize_one(str(tmp_path / "missing.png"), dict(plain["meta"])) is None
    (tmp_path / "bad.png").write_bytes(b"not a picture")
    assert loc.localize_one(str(tmp_path / "bad.png"), dict(plain["meta"])) is None
    with H._flags(mods, "all"):
        alone = _fix(loc.localize_one(fr[0][1], dict(plain["meta"]), max_seconds=1e9))
    assert alone is not None
