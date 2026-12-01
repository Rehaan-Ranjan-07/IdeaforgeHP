"""Golden (characterisation) tests of the high-altitude code: the same seeded inputs as when tests/golden/highalt/*.json were produced from the
ORIGINAL high-altitude source package go through the code in this repository (pipelines.high_alt) and must give the same answers. CPU only: numpy,
OpenCV, scipy, pyproj and rasterio (pinned in requirements-ci.txt), no torch, no weights, no GPU, no real map or frames.

If one of these fails, the BEHAVIOUR of the code changed. Fix the code, or, when the change is intended, justify it in the PR and run
scripts/update_golden.py (see tests/golden/highalt/README.md).

Also here: the 30 s guard (TimedLocator) with a fake clock, and the per-image rule on the real code (the same frames in another order give the
same answers; the frame cache is empty after every frame, failures included).

Named golden_test_*.py so that `python -m unittest discover tests` (stdlib only, run by the guidelines workflow) does not import it.
"""
import json
import types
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
    mods.pipeline.FLAT_CACHE.reset()
    yield
    mods.fast.set_flags("none")
    mods.dense.reset_edge()
    mods.pipeline.FLAT_CACHE.reset()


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


def test_the_sigma_sized_windows_are_in_the_goldens():
    """re-check 8 sigma, precise check 2 sigma, height sweep 2 sigma per temperature, tile window 4 sigma: the golden of the whole run holds them
    as metres, and they are those multiples of the PS sigma (so the golden cannot silently drift to other numbers)."""
    run = _golden("locate_plain")["run"]
    sig = run["sigma_h"]
    assert run["recheck_m"] == pytest.approx(8 * sig, rel=1e-6) and run["fine_window_m"] == pytest.approx(2 * sig, rel=1e-6)
    seen = {w[1] for w in run["windows"] if w[0] != "tile_window"}
    assert any(abs(v - 8 * sig) < 1e-4 for v in seen) and any(abs(v - 2 * sig) < 1e-4 for v in seen)
    tile = [w[1] for w in run["windows"] if w[0] == "tile_window"]
    assert tile and all(abs(t - 4 * sig) < 0.05 * 4 * sig for t in tile)       # sigma at the answer's height, within the sweep's few percent
    assert _golden("constants")["tiles"] == dict(TILE_GRID=3, TILE_FRAC=0.5, TILE_SEARCH_SIGMA=4.0, TILE_TOL_SIGMA=2.0)


def test_the_tile_vote_decides_the_answer_at_four_ninths(mods):
    """The golden runs end at 'ok' with every tile agreeing, and at 'refused' with 3 of 7 (just under 4/9): the bar is the one the code has."""
    assert _golden("locate_plain")["run"]["status"] == "ok"
    refused = _golden("locate_no_match")["run"]
    assert refused["status"] == "refused" and refused["pos"] is None and refused["tile_cons"] < 4 / 9
    assert mods.reject.refuse(3 / 7, "tile") and not mods.reject.refuse(4 / 9, "tile")


# ------------------------------------------------------------------------------------------------ the 30 s guard
class _Clock:
    def __init__(self, t=0.0):
        self.t = t

    def perf_counter(self):
        return self.t


@pytest.fixture()
def timed(monkeypatch):
    """A TimedLocator that needs no map, a stand-in for the base class's fallback chain that records its calls, and a fake clock."""
    from pipelines.high_alt import timed as timed_mod
    from pipelines.high_alt.ppt.search.locate import Locator
    calls = []
    monkeypatch.setattr(Locator, "_try_fallback", lambda self, *a: calls.append(a) or ("chain ran", a[4]))
    clock = _Clock()
    monkeypatch.setattr(timed_mod, "time", types.SimpleNamespace(perf_counter=clock.perf_counter))
    return timed_mod.TimedLocator.__new__(timed_mod.TimedLocator), clock, calls


def _try(loc, k=1):
    return loc._try_fallback("img", {}, "fr", "sampler", {"rank": k}, k, "F0", 5.0, "frame_fn0", None, [])


def test_the_guard_skips_a_fallback_chain_the_time_left_cannot_cover(timed):
    loc, clock, calls = timed
    loc.begin(100.0, 130.0)                 # started at 100 s, must answer by 130 s
    clock.t = 110.0                         # 10 s used, 10 s more would end at 120
    assert _try(loc)[0] == "chain ran"
    clock.t = 115.0                         # 15 used + 15 more = 130: exactly the deadline is still allowed
    assert _try(loc)[0] == "chain ran"
    assert len(calls) == 2
    clock.t = 115.001                       # one more millisecond: it cannot be covered
    log, adopted = _try(loc, k=2)
    assert log == dict(rank=3, result="skipped_time_budget") and adopted is None
    clock.t = 125.0
    assert _try(loc, k=3)[0] == dict(rank=4, result="skipped_time_budget")
    assert len(calls) == 2                  # nothing was started


def test_the_guard_is_off_without_a_deadline_and_cleared_by_end(timed):
    loc, clock, calls = timed
    clock.t = 1e9
    assert type(loc).t_start is None and type(loc).deadline is None
    assert _try(loc)[0] == "chain ran"      # no begin(): no guard
    loc.begin(0.0, 10.0)
    assert (loc.t_start, loc.deadline) == (0.0, 10.0)
    assert _try(loc)[0] == dict(rank=2, result="skipped_time_budget")
    loc.end()
    assert (loc.t_start, loc.deadline) == (None, None)
    assert _try(loc)[0] == "chain ran"      # a new frame starts unguarded until its own begin()
    assert len(calls) == 2


def test_the_guard_looks_at_this_frames_clock_only(timed):
    """A second frame with its own start gets its own budget: nothing of the first one's clock is carried."""
    loc, clock, calls = timed
    loc.begin(0.0, 20.0)
    clock.t = 15.0
    assert _try(loc)[0] == dict(rank=2, result="skipped_time_budget")
    loc.end()
    loc.begin(1000.0, 1020.0)
    clock.t = 1004.0
    assert _try(loc)[0] == "chain ran"


# ------------------------------------------------------------------------------------------------ per-image rule on the real code
def _localizer(mods, sc, tmp):
    """The Localizer as load() builds it (constants.json), around a real TimedLocator on the synthetic map; no DEM, no preprocessing."""
    from pipelines.high_alt.localizer import Localizer
    from pipelines.high_alt.timed import TimedLocator
    loc = Localizer()
    loc.c = CONSTANTS
    loc.pre = None
    loc.loc = H.make_locator(mods, sc, TimedLocator)
    loc.flat_cache = mods.pipeline.FLAT_CACHE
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
    with H._flags(mods, "all,cand_fallback,fallback_quick_vote"):
        got = {}
        for order in ("ABC", "CBA"):
            for name in order:
                _, path, meta = next(f for f in fr if f[0] == name)
                answer = _fix(loc.localize_one(path, meta, max_seconds=1e9))
                got.setdefault(name, []).append(answer)
                assert mods.pipeline.FLAT_CACHE.key is None, "the frame cache must be empty after every frame"
    for name, answers in got.items():
        assert all(a == answers[0] for a in answers), f"frame {name} answered differently depending on the order: {answers}"
    assert got["A"][0] is not None and got["B"][0] is not None and got["C"][0] is None
    golden = _golden("locate_plain")["run"]
    pos = H.metres(plain, got["A"][0][0], got["A"][0][1])
    assert pos == pytest.approx(golden["pos"], abs=H.LOCATE_ATOL)
    assert got["A"][0][2] == pytest.approx(golden["tile_cons"], abs=1e-9)


def test_a_failing_frame_leaves_no_state_behind(mods, frames, tmp_path):
    """An unreadable file answers None (never an exception) and the frame cache is empty afterwards; the next frame is not affected."""
    plain, fr = frames
    loc = _localizer(mods, plain, tmp_path)
    mods.pipeline.FLAT_CACHE.key = "left over from another photo"
    assert loc.localize_one(str(tmp_path / "missing.png"), dict(plain["meta"])) is None
    assert mods.pipeline.FLAT_CACHE.key is None
    (tmp_path / "bad.png").write_bytes(b"not a picture")
    assert loc.localize_one(str(tmp_path / "bad.png"), dict(plain["meta"])) is None
    with H._flags(mods, "all"):
        alone = _fix(loc.localize_one(fr[0][1], dict(plain["meta"]), max_seconds=1e9))
    assert alone is not None


def test_timed_locator_without_a_deadline_answers_like_the_original_locator(mods, frames):
    """The one thing serving adds (the 30 s guard) changes nothing when it does not fire: the answer is the golden one, byte for byte the Locator's."""
    plain, _ = frames
    from pipelines.high_alt.timed import TimedLocator
    got = H._run_locate(mods, plain, cls=TimedLocator)
    golden = _golden("locate_plain")
    bad = H.compare("locate_plain", {"scene": golden["scene"], "run": got}, golden)
    assert not bad, "\n".join(bad)
