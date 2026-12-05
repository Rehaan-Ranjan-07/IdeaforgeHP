"""FAST fine_narrow_check / fine_narrow_recheck (default off): fewer turns in the precise check and the re-check.

Run on CPU torch (PPT_DEVICE=cpu); the scene is the synthetic look-alike map of test_area."""
import numpy as np
import pytest

from high_alt.common import fast
from high_alt.runner import area
from test_area import lookalike_scene  # noqa: F401  (the synthetic look-alike map fixture)

FULL = area.FINE_ROTATIONS


@pytest.fixture(autouse=True)
def _flags_reset():
    saved = dict(fast.ON)
    yield
    fast.ON.clear()
    fast.ON.update(saved)


def test_flags_are_opt_in():
    for f in ("fine_narrow_check", "fine_narrow_recheck"):
        assert f in fast.FLAGS and f in fast.OPT_IN
        assert not fast.parse("all")[f] and not fast.parse("exact")[f]
        assert fast.parse(f"all,{f}")[f]


def test_narrow_rotations_window_and_neighbours():
    assert area.narrow_rotations(FULL, 0.0, 4.0) == (-4.0, -2.0, 0.0, 2.0, 4.0)
    assert area.narrow_rotations(FULL, 3.0, 4.0) == (0.0, 2.0, 4.0, 6.0)
    assert area.narrow_rotations(FULL, 12.0, 4.0) == (8.0, 10.0)               # coarse turn beyond the fine range
    assert area.narrow_rotations(FULL, 40.0, 4.0) == FULL                      # nothing in range: the full list
    assert area.narrow_rotations(FULL, np.nan, 4.0) == tuple(FULL)
    assert area.narrow_rotations(FULL, None, 4.0) == tuple(FULL)
    assert area.narrow_rotations(FULL, 2.0, neighbours=1) == (0.0, 2.0, 4.0)
    assert area.narrow_rotations(FULL, -10.0, neighbours=1) == (-10.0, -8.0)    # list end
    assert area.narrow_rotations(FULL, 5.0, neighbours=1) in {(2.0, 4.0, 6.0), (4.0, 6.0, 8.0)}


def test_fell_short_rules():
    nar = (-4.0, -2.0, 0.0, 2.0, 4.0)
    ok = dict(success=True, dense_score=0.4, dense_rot=0.0)
    assert not area._narrow_fell_short(ok, nar, FULL, 0.1)
    assert area._narrow_fell_short(dict(ok, success=False), nar, FULL, 0.1)
    assert area._narrow_fell_short(dict(ok, dense_score=0.05), nar, FULL, 0.1)
    assert area._narrow_fell_short(dict(ok, dense_rot=4.0), nar, FULL, 0.1)    # on the edge, the full list goes on
    assert area._narrow_fell_short(dict(ok, dense_rot=-4.0), nar, FULL, 0.1)
    assert not area._narrow_fell_short(dict(ok, dense_rot=10.0), (8.0, 10.0), FULL, 0.1)   # edge of the full list too


@pytest.fixture
def calls(monkeypatch):
    """Record the turn list of every localize_dense call made by area.py."""
    log = []
    real = area.localize_dense

    def spy(*a, **k):
        log.append(tuple(k.get("rotations", ())))
        return real(*a, **k)
    monkeypatch.setattr(area, "localize_dense", spy)
    return log


def _run(scene, start, coarse_rot, flags, recheck_m=300.0):
    fast.set_flags(flags)
    tm, F, true_ne, look_ne = scene
    return area.area_localize(lambda ne: F, tm.sample, start, 60.0, max_px=240, topk=1, fine_search_m=20.0,
                              min_score=0.05, crop_max_m=60.0, rotations=FULL, coarse_rotations=(coarse_rot,),
                              refine=False, recheck_m=recheck_m, winner="rank1", try_search="c2f")


def test_narrowed_check_and_recheck_give_the_same_answer_with_fewer_turns(lookalike_scene, calls):
    sc = lookalike_scene
    true_ne = sc[2]
    off = _run(sc, true_ne + 10.0, 0.0, "none")
    n_off = list(calls)
    calls.clear()
    on = _run(sc, true_ne + 10.0, 0.0, "fine_narrow_check,fine_narrow_recheck")
    n_on = list(calls)
    assert off["success"] and on["success"]
    assert np.hypot(on["est_n"] - off["est_n"], on["est_e"] - off["est_e"]) < 1.0
    assert on["info"]["recheck_action"] == off["info"]["recheck_action"] == "confirmed"
    assert len(n_off) >= 2 and n_off[0] == n_off[1] == tuple(FULL)             # without the flags: the full 11 turns twice
    assert n_off[2:] == [(0.0,)] and n_on[2:] == [(0.0,)]                      # (then the refinement's one found turn)
    assert n_on[0] == (-4.0, -2.0, 0.0, 2.0, 4.0)                              # precise check: +-4 deg around the coarse 0 deg
    assert len(n_on[1]) == 3 and 0.0 in n_on[1]                                # re-check: the found turn and its neighbours
    assert on["info"]["recheck_turns"] == 3 and not on["info"]["recheck_narrow_fallback"]
    assert on["candidates"][0]["fine_turns"] == 5 and not on["candidates"][0]["fine_narrow_fallback"]


def test_narrowed_recheck_still_moves_off_a_lookalike(lookalike_scene, calls):
    sc = lookalike_scene
    tm, F, true_ne, look_ne = sc
    on = _run(sc, look_ne, 0.0, "fine_narrow_check,fine_narrow_recheck")
    assert on["success"] and on["info"]["recheck_action"] == "moved", on["info"]
    assert np.hypot(on["est_n"] - true_ne[0], on["est_e"] - true_ne[1]) < 3.0


def test_wrong_coarse_turn_falls_back_to_the_full_walk(lookalike_scene, calls):
    sc = lookalike_scene
    true_ne = sc[2]
    off = _run(sc, true_ne + 10.0, 12.0, "none")
    calls.clear()
    on = _run(sc, true_ne + 10.0, 12.0, "fine_narrow_check")      # coarse turn 12 deg, the truth is 0 deg
    c = on["candidates"][0]
    assert calls[0] == (8.0, 10.0)                                 # narrowed first ...
    assert c["fine_narrow_fallback"] and c["fine_turns"] == len(FULL)   # ... then not trusted
    assert calls[1] == tuple(FULL)
    assert np.hypot(on["est_n"] - off["est_n"], on["est_e"] - off["est_e"]) < 1.0
