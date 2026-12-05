"""FAST sweep_carry_temp / sweep_parabola (default off): the height-sweep walk over the temperature ladder.

plan_sweep is pure (run(T) -> score), so the walk is tested on synthetic score curves without any frame or map."""
import numpy as np
import pytest

from high_alt.common import fast
from high_alt.runner.locate import CARRY_GUARD, parabola_vertex, plan_sweep

LADDER = [10.0, 20.0, 30.0, 40.0, 50.0]


def curve(t_star, peak=0.5, k=0.0008, noise=None):
    """Smooth precise-score curve, maximum at t_star (the shape the sweep sees: the score is smooth in f(T))."""
    def f(T):
        return peak - k * (T - t_star) ** 2
    return f


def walk(f, **kw):
    seen = []

    def run(T):
        seen.append(T)
        return f(T)
    plan = plan_sweep(LADDER, run, **kw)
    assert plan["visited"] == seen                      # visited = exactly the run() calls, no repeats
    return plan, max(seen, key=lambda T: (f(T), -T))


def original_hill(f):
    """sweep_hill as it is in _height_sweep today: 20, 10, then up while each step beats the one below."""
    seen = [20.0, 10.0]
    j, prev = 2, 20.0
    while j < len(LADDER):
        seen.append(LADDER[j])
        if not f(LADDER[j]) > f(prev):
            break
        prev = LADDER[j]
        j += 1
    return seen


def test_flags_are_opt_in():
    for flag in ("sweep_carry_temp", "sweep_parabola"):
        assert flag in fast.FLAGS and flag in fast.OPT_IN
        assert not fast.parse("all")[flag] and not fast.parse("exact")[flag]
        assert fast.parse(f"all,{flag}")[flag]


@pytest.mark.parametrize("t_star", [8.0, 10.0, 17.0, 20.0, 24.0, 30.0, 36.0, 40.0, 50.0])
def test_default_walk_is_the_current_sweep_hill(t_star):
    f = curve(t_star)
    plan, _ = walk(f)
    assert plan["visited"] == original_hill(f) and not plan["reopened"]


def test_parabola_vertex():
    assert parabola_vertex([10, 20, 30], [0.1, 0.4, 0.3]) == pytest.approx(
        -np.polyfit([10, 20, 30], [0.1, 0.4, 0.3], 2)[1] / (2 * np.polyfit([10, 20, 30], [0.1, 0.4, 0.3], 2)[0]))
    assert parabola_vertex([10, 20, 30], [0.1, 0.2, 0.3]) is None            # a straight line: no maximum
    assert parabola_vertex([10, 20, 30], [0.3, 0.2, 0.3]) is None            # convex
    assert parabola_vertex([10, 20, 30], [0.1, np.nan, 0.3]) is None
    assert parabola_vertex([10, 10, 30], [0.1, 0.2, 0.3]) is None
    assert parabola_vertex([10, 20], [0.1, 0.2]) is None


@pytest.mark.parametrize("t_star", [8.0, 10.0, 17.0, 20.0, 24.0, 26.0, 30.0, 33.0, 36.0, 40.0, 44.0, 50.0])
def test_parabola_finds_the_same_best_temperature_with_no_more_evaluations(t_star):
    f = curve(t_star)
    base, best0 = walk(f)
    para, best1 = walk(f, parabola=True)
    assert best1 == best0, (t_star, base["visited"], para["visited"])
    assert len(para["visited"]) <= len(base["visited"])


def test_parabola_saves_the_probe_beyond_a_peak_at_30():
    f = curve(30.0)
    assert walk(f)[0]["visited"] == [20.0, 10.0, 30.0, 40.0]
    assert walk(f, parabola=True)[0]["visited"] == [20.0, 10.0, 30.0]       # vertex at 30 < 35: 40 is not probed


def test_parabola_still_probes_40_and_50_when_the_peak_is_at_the_edge():
    assert walk(curve(50.0), parabola=True)[0]["visited"] == [20.0, 10.0, 30.0, 40.0, 50.0]
    assert walk(curve(42.0), parabola=True)[1] == 40.0


def test_carry_start_on_the_right_temperature_takes_two_evaluations():
    f = curve(30.0)
    plan, best = walk(f, start=30.0, side=1, ref_score=0.49)
    assert best == 30.0 and plan["visited"] == [30.0, 40.0] and not plan["reopened"]
    plan, best = walk(f, start=30.0, side=-1, ref_score=0.49)
    assert best == 30.0 and plan["visited"] == [30.0, 20.0]


def test_carry_climbs_when_the_neighbour_is_better():
    f = curve(40.0)
    plan, best = walk(f, start=30.0, side=1, ref_score=0.45)
    assert best == 40.0 and plan["visited"][:2] == [30.0, 40.0]
    plan, best = walk(curve(10.0), start=30.0, side=-1, ref_score=0.35)
    assert best == 10.0 and 20.0 in plan["visited"]


def test_carry_neighbour_falls_back_to_the_other_side_at_the_ladder_end():
    plan, best = walk(curve(50.0), start=50.0, side=1, ref_score=0.5)
    assert plan["visited"] == [50.0, 40.0] and best == 50.0
    plan, best = walk(curve(10.0), start=10.0, side=-1, ref_score=0.5)
    assert plan["visited"] == [10.0, 20.0] and best == 10.0


def test_carry_guard_reopens_the_full_ladder_when_the_start_scores_low():
    f = curve(20.0)                                   # the air got colder: the old prior says 40 C
    plan, best = walk(f, start=40.0, side=1, ref_score=0.50)
    assert plan["reopened"] and best == 20.0
    assert plan["visited"][0] == 40.0 and set(plan["visited"]) >= {20.0, 10.0, 30.0}
    assert len(plan["visited"]) == len(set(plan["visited"]))                  # nothing evaluated twice


def test_carry_guard_boundary():
    f = lambda T: 0.40 if T == 30.0 else 0.30                              # noqa: E731
    assert not walk(f, start=30.0, side=1, ref_score=0.40 / CARRY_GUARD)[0]["reopened"]      # exactly at the guard
    assert walk(f, start=30.0, side=1, ref_score=0.40 / CARRY_GUARD + 0.01)[0]["reopened"]


def test_no_match_scores_do_not_break_the_walk():
    f = lambda T: np.nan                                                     # noqa: E731
    plan, _ = walk(f)
    assert plan["visited"] == [20.0, 10.0, 30.0]                           # nan > nan is False: stops at the first step up
    plan, _ = walk(f, start=30.0, side=1, ref_score=0.4)
    assert plan["reopened"]


def test_carry_with_parabola_runs_both_rules():
    plan, best = walk(curve(40.0), start=30.0, side=1, ref_score=0.45, parabola=True)
    assert best == 40.0


# ---- Locator._height_sweep with a stubbed matcher: history -> start temperature ----------------------------------------

def _locator(monkeypatch, t_true, flags):
    """A Locator shell (no map) whose precise check scores a smooth curve peaking at air temperature t_true."""
    from collections import deque
    from types import SimpleNamespace
    from high_alt.runner import locate
    fast.set_flags(flags)
    loc = object.__new__(locate.Locator)
    loc.height_temps, loc.fine_kw, loc._deadline, loc.mo = locate.HEIGHT_TEMPS_C, dict(rotations=(0.0,)), None, 60.0
    loc.sweep, loc._T_hist, loc._S_hist, loc._sweep_best = True, deque(maxlen=locate.CARRY_KEEP), deque(maxlen=locate.CARRY_KEEP), (np.nan, np.nan)
    loc.ground_z_fn = lambda fr: None
    loc._frame_fn = lambda img, m, fr: (lambda ne: SimpleNamespace(h=float(m["alt"]), cam=SimpleNamespace(fx=200.0)), None)
    base = 300.0

    def score_of(T):
        return 0.5 - 0.0008 * (T - t_true) ** 2

    def fake_dense(F, sampler, ane, gsd, **kw):
        T = (F.h / base) * 288.15 - 273.15                       # invert height_factor at take-off 0 m
        return dict(success=True, dense_score=score_of(T), est_n=ane[0], est_e=ane[1], est0_n=ane[0], est0_e=ane[1],
                    dense_rot=0.0)
    monkeypatch.setattr(locate, "localize_dense", fake_dense)
    return loc, base


def _sweep(loc, base):
    m = {"alt": base, "alt_takeoff_pt_dem": 0.0}
    res = dict(est_n=0.0, est_e=0.0, success=True, dense_score=0.0)
    _, _, hs = loc._height_sweep(None, m, None, None, res, None, 60.0)
    return hs


def test_sweep_without_new_flags_logs_nothing_new(monkeypatch):
    loc, base = _locator(monkeypatch, 30.0, "sweep_hill")
    hs = _sweep(loc, base)
    assert "height_order" not in hs and "height_reopened" not in hs
    assert hs["height_T"] == 30.0 and hs["height_nevals"] == 4            # 20, 10, 30, 40


def test_carry_prior_needs_three_answered_frames_then_halves_the_evaluations(monkeypatch):
    loc, base = _locator(monkeypatch, 30.0, "sweep_hill,sweep_carry_temp")
    n = []
    for _ in range(5):
        hs = _sweep(loc, base)
        assert hs["height_T"] == 30.0
        n.append(hs["height_nevals"])
        loc._note_temp({"refused": False}, {"success": True})
    assert n[:3] == [4, 4, 4] and n[3:] == [2, 2], n                      # default walk x3, then the carried start
    assert json_visited(hs)[0] == 30.0


def json_visited(hs):
    import json
    return json.loads(hs["height_order"])


def test_refused_or_failed_frames_do_not_feed_the_prior(monkeypatch):
    loc, base = _locator(monkeypatch, 30.0, "sweep_hill,sweep_carry_temp")
    _sweep(loc, base)
    loc._note_temp({"refused": True}, {"success": True})
    loc._note_temp({"refused": False}, {"success": False})
    assert len(loc._T_hist) == 0
    loc._note_temp({"refused": False}, {"success": True})
    assert list(loc._T_hist) == [30.0]
    fast.set_flags("sweep_hill")                                           # without the flag nothing is recorded
    loc._note_temp({"refused": False}, {"success": True})
    assert len(loc._T_hist) == 1


def test_carry_prior_reopens_when_the_air_temperature_changes(monkeypatch):
    loc, base = _locator(monkeypatch, 40.0, "sweep_hill,sweep_carry_temp")
    for _ in range(4):
        _sweep(loc, base)
        loc._note_temp({"refused": False}, {"success": True})
    assert loc._T_hist[-1] == 40.0
    loc2, base = _locator(monkeypatch, 20.0, "sweep_hill,sweep_carry_temp")      # same history, colder air now
    loc2._T_hist.extend(loc._T_hist)
    loc2._S_hist.extend(loc._S_hist)
    hs = _sweep(loc2, base)
    assert hs["height_T"] == 20.0 and hs["height_reopened"] is True
    assert json_visited(hs)[0] == 40.0


def test_parabola_through_the_locator_saves_the_probe_beyond_the_peak(monkeypatch):
    loc, base = _locator(monkeypatch, 30.0, "sweep_hill,sweep_parabola")
    hs = _sweep(loc, base)
    assert hs["height_T"] == 30.0 and hs["height_nevals"] == 3 and json_visited(hs) == [20.0, 10.0, 30.0]
