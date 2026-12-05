"""E2 candidate extension and call-saving knobs (low_alt/e2.py), and the SAMF / SAMF-D1 switch (low_alt/retriever.py). No GPU.

The logic is the bundle's eval/x3_rerank.py "LOWALT E2" + policy (4 Dec 2026), moved into pure functions that locate.py calls.
"""
import json

import pytest

from low_alt import e2 as E2
from low_alt import retriever as RT

ENV = ["GEOLOC_X3_EXTRA", "GEOLOC_X3_EXTRA_MAX", "GEOLOC_X3_ES", "GEOLOC_X3_EXTRA_FLOOR", "GEOLOC_X3_CAP", "GEOLOC_X3_GATE_PSR",
       "GEOLOC_SAMF_IMPL", "GEOLOC_D1_CKPT", "GEOLOC_D1_DIR"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)


def test_everything_is_off_by_default():
    s = E2.settings()
    assert s["extra"] == 0 and s["es"] == 0 and s["cap"] == 0 and s["gate_psr"] == 0 and s["extra_floor"] == 0
    assert not E2.runs_extras(s, any_valid=False, alt_m=100.0, psr=1.0)       # extra = 0: E2 never runs
    assert not E2.stop_after(s, dict(centre_px=(1, 1), inliers=500))
    assert not E2.cap_reached(s, 1000)
    assert RT.impl() == "samf" and RT.bank_dir() == "samf"
    assert json.load(open(E2.HERE + "/speed.json"))["retriever"] == "samf"


def test_settings_precedence_defaults_then_speed_json_then_env(monkeypatch):
    assert E2.settings(dict(e2=dict(extra=10, cap=12)))["cap"] == 12
    monkeypatch.setenv("GEOLOC_X3_CAP", "7")
    monkeypatch.setenv("GEOLOC_X3_GATE_PSR", "9.5")
    s = E2.settings(dict(e2=dict(extra=10, cap=12, not_a_knob=3)))
    assert (s["extra"], s["cap"], s["gate_psr"], s["extra_max_alt_m"]) == (10, 7, 9.5, 250.0)
    assert isinstance(s["cap"], int) and isinstance(s["gate_psr"], float) and "not_a_knob" not in s


def test_runs_extras_conditions():
    s = E2.settings(dict(e2=dict(extra=10)))
    assert E2.runs_extras(s, False, alt_m=120.0, psr=1.0)
    assert not E2.runs_extras(s, True, 120.0, 1.0)                           # a valid fit exists
    assert not E2.runs_extras(s, False, 250.0, 1.0)                          # gate is strict: alt < 250
    assert not E2.runs_extras(s, False, float("nan"), 1.0)
    g = E2.settings(dict(e2=dict(extra=10, gate_psr=8)))
    assert E2.runs_extras(g, False, 120.0, 8.0) and not E2.runs_extras(g, False, 120.0, 8.1)


def test_extra_places_order_and_skips():
    lists = {"vote": [(0, 0), (100, 0)], "sq": [(0, 3), (1000, 0), (2000, 0)], "sq2": [(5000, 0)]}
    seen = [(0.0, 0.0)]                                                      # CFOG's top places; tile side 100 -> radius 50
    out = list(E2.extra_places(lists, seen, tile_side=100.0, n=3))
    # rank 0: sorted names sq, sq2, vote -> sq (0,3) and vote (0,0) are within 50 of the seen place; sq2 (5000,0) is new
    assert [(j, n) for j, n, _ in out] == [(0, "sq2"), (1, "sq"), (1, "vote"), (2, "sq")]
    assert [p for _, _, p in out] == [(5000, 0), (1000, 0), (100, 0), (2000, 0)]
    assert seen[-1] == (2000, 0) and len(seen) == 5                          # seen grew with every yielded place


def test_extra_places_skips_a_place_close_to_one_just_yielded():
    lists = {"a": [(0, 0)], "b": [(30, 0)]}                                  # b is within half a tile of a: skipped
    assert [n for _, n, _ in E2.extra_places(lists, [], 100.0, 1)] == ["a"]
    assert [n for _, n, _ in E2.extra_places({"a": [(0, 0)], "b": [(30, 0)]}, [], 50.0, 1)] == ["a", "b"]   # 30 > 0.5 * 50


def test_keep_lists_takes_the_top_n_as_floats():
    src = [("sq", [dict(centre_e=1, centre_n=2), dict(centre_e=3, centre_n=4), dict(centre_e=5, centre_n=6)]), ("vote", [])]
    assert E2.keep_lists(src, 2) == {"sq": [(1.0, 2.0), (3.0, 4.0)], "vote": []}


def test_policy_knobs():
    s = E2.settings(dict(e2=dict(extra=10, es=60, extra_floor=20, cap=12)))
    assert E2.stop_after(s, dict(centre_px=(0, 0), inliers=60)) and not E2.stop_after(s, dict(centre_px=(0, 0), inliers=59))
    assert not E2.stop_after(s, dict(inliers=999, reason="x"))                # an invalid fit never stops the loop
    assert not E2.cap_reached(s, 11) and E2.cap_reached(s, 12)
    assert E2.counts(s, 20) and not E2.counts(s, 19)


def _src(n, step=1000.0, y=0.0):
    return [dict(centre_e=i * step, centre_n=y) for i in range(n)]


def _probe(valid_at, inliers=30):
    calls = []

    def probe(j, src, ce, cn):
        calls.append((j, src))
        ok = (src, j) in valid_at
        return dict(inliers=inliers if ok else 4, valid=ok, matches=60, e=1.0, n=2.0)
    return probe, calls


def test_run_extras_loop_collects_the_valid_fit_and_logs_every_call():
    cfg = E2.settings(dict(e2=dict(extra=2)))
    sources = [("sq", _src(2)), ("vote", _src(2, y=500.0))]
    x3_list = [dict(centre_e=0.0, centre_n=0.0)]              # sq's first place is one CFOG already matched: skipped
    probe, calls = _probe({("vote", 1)})
    fits, log, n, t, timed_out = E2.run_extras(cfg, sources, x3_list, 100.0, 120.0, 5.0, False, 10, probe, rank0=10)
    assert calls == [(0, "vote"), (1, "sq"), (1, "vote")] and n == 3 and not timed_out and t >= 0
    assert fits == [dict(rank=11, inliers=30, matches=60, e=1.0, n=2.0)]
    assert [(e["src"], e["list_rank"], e["valid"]) for e in log] == [("vote", 0, False), ("sq", 1, False), ("vote", 1, True)]
    assert log[2]["e"] == 1.0 and log[2]["matches"] == 60 and "e" not in log[0]


def test_run_extras_does_nothing_when_off_gated_or_a_fit_exists():
    sources, x3 = [("sq", _src(3))], [dict(centre_e=-9e9, centre_n=0.0)]
    probe, calls = _probe({("sq", 0)})
    on = E2.settings(dict(e2=dict(extra=3)))
    for cfg, alt, any_valid in ((E2.settings(), 100.0, False), (on, 100.0, True), (on, 300.0, False)):
        assert E2.run_extras(cfg, sources, x3, 100.0, alt, 1.0, any_valid, 10, probe) == ([], [], 0, 0.0, False)
    assert calls == []


def test_run_extras_cap_counts_the_main_calls_too():
    cfg = E2.settings(dict(e2=dict(extra=3, cap=12)))
    probe, calls = _probe(set())
    fits, log, n, t, to = E2.run_extras(cfg, [("sq", _src(3))], [dict(centre_e=-9e9, centre_n=0.0)], 100.0, 100.0, 1.0, False, 10, probe)
    assert n == 2 and len(calls) == 2                          # 10 main calls + 2 extras = the cap of 12


def test_run_extras_floor_logs_but_does_not_count_a_weak_fit():
    cfg = E2.settings(dict(e2=dict(extra=1, extra_floor=40)))
    probe, _ = _probe({("sq", 0)}, inliers=30)
    fits, log, n, t, to = E2.run_extras(cfg, [("sq", _src(1))], [dict(centre_e=-9e9, centre_n=0.0)], 100.0, 100.0, 1.0, False, 10, probe)
    assert fits == [] and log[0]["valid"] and log[0]["inliers"] == 30 and n == 1


def test_run_extras_stops_when_the_time_budget_is_gone():
    cfg = E2.settings(dict(e2=dict(extra=3)))
    probe, calls = _probe(set())
    state = iter([False, True, True])
    fits, log, n, t, to = E2.run_extras(cfg, [("sq", _src(3))], [dict(centre_e=-9e9, centre_n=0.0)], 100.0, 100.0, 1.0, False, 0, probe,
                                         out_of_time=lambda: next(state))
    assert to is True and n == 1 and len(calls) == 1


def test_retriever_switch(monkeypatch, tmp_path):
    monkeypatch.setenv("GEOLOC_SAMF_IMPL", "d1")
    monkeypatch.setenv("GEOLOC_D1_CKPT", str(tmp_path / "d1.pth"))
    c = dict(whiten=dict(prefix_primary="samf"))
    assert RT.impl() == "d1" and RT.bank_dir() == "d1" and RT.whiten_prefix(c) == "d1"
    env = RT.child_env()
    assert env["GEOLOC_SAMF_IMPL"] == "d1" and env["GEOLOC_D1_CKPT"] == str(tmp_path / "d1.pth")
    assert RT.d1_dir().endswith("third_party/samf_d1")
    monkeypatch.setenv("GEOLOC_SAMF_IMPL", "samf")
    assert RT.bank_dir() == "samf" and RT.whiten_prefix(c) == "samf" and list(RT.child_env()) == ["GEOLOC_SAMF_IMPL"]
    monkeypatch.setenv("GEOLOC_SAMF_IMPL", "dino")
    with pytest.raises(ValueError):
        RT.impl()
