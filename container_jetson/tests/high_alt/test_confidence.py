"""Confidence of an answer (high_alt/runner/confidence.py): P(error <= 2 sigma) from the tile consensus, parameter-free."""
import numpy as np
import pytest

from high_alt.runner import confidence as C


def test_constants_are_the_documented_ones():
    assert (C.CONF_FLOOR, C.CONF_CAP, C.FALLBACK_CAP) == (0.02, 0.99, 0.5)


def test_consensus_is_the_confidence_inside_the_range():
    for c in (1 / 3, 5 / 9, 0.75, 8 / 9):
        assert C.of_values(c) == pytest.approx(round(c, 3))


def test_never_certain_never_impossible():
    assert C.of_values(1.0) == 0.99
    assert C.of_values(0.0) == 0.02


def test_monotone_and_in_unit_range():
    x = np.linspace(0, 1, 101)
    v = np.array([C.of_values(c) for c in x])
    assert (np.diff(v) >= 0).all() and v.min() >= 0 and v.max() <= 1


def test_no_answer_position_is_nan_and_no_evidence_is_the_floor():
    assert np.isnan(C.of_values(1.0, has_answer=False))
    assert C.of_values(np.nan) == 0.02 and C.of_values(None) == 0.02       # answer exists, tile vote missing (timeout, other rule)


def test_fallback_candidate_is_capped():
    assert C.of_values(1.0, answer_rank=2) == 0.5
    assert C.of_values(0.3, answer_rank=3) == 0.3
    assert C.of_values(1.0, answer_rank=1) == 0.99


def test_row_and_frame_agree_and_old_logs_work():
    pd = pytest.importorskip("pandas")                                       # not in the container image
    rows = [dict(lat_answer=1.0, tile_cons=1.0, answer_rank=1), dict(lat_answer=1.0, tile_cons=0.444, answer_rank=1),
            dict(lat_answer=np.nan, tile_cons=np.nan, answer_rank=1), dict(lat_answer=1.0, tile_cons=0.9, answer_rank=2)]
    d = pd.DataFrame(rows)
    f = C.of_frame(d)
    r = np.array([C.of_row(x) for x in rows])
    np.testing.assert_array_equal(np.isnan(f), np.isnan(r))
    np.testing.assert_allclose(f[~np.isnan(f)], r[~np.isnan(r)])
    assert list(f[[0, 1, 3]]) == [0.99, 0.444, 0.5]
    old = pd.DataFrame(dict(lat=[1.0, np.nan], lat_answer=[1.0, 1.0], tile_cons=[1.0, 0.2]))     # no answer_rank column
    assert list(C.of_frame(old)) == [0.99, 0.2]


# --- container port (high_alt 8.1.0): the serve switch, OFF by default ---

def test_serve_confidence_is_off_by_default(monkeypatch):
    from high_alt.runner import serve
    monkeypatch.delenv("HIGH_ALT_CONF", raising=False)
    monkeypatch.delenv("HIGH_ALT_SETTINGS_JSON", raising=False)
    assert serve.SETTINGS["confidence"] is False and serve.settings()["confidence"] is False
    monkeypatch.setenv("HIGH_ALT_CONF", "1")
    assert serve.settings()["confidence"] is True
    monkeypatch.setenv("HIGH_ALT_CONF", "0")
    assert serve.settings()["confidence"] is False
    monkeypatch.setenv("HIGH_ALT_CONF", "yes")
    with pytest.raises(ValueError):
        serve.settings()


def test_serve_answer_confidence_off_is_the_old_value_on_is_the_v2_rule():
    from high_alt.runner import serve
    for tc, rank in ((1.0, 1), (0.0, 1), (5 / 9, 1), (0.9, 2), (np.nan, 1)):
        o = dict(tile_cons=tc, answer_rank=rank)
        old = min(1.0, max(0.0, tc)) if np.isfinite(tc) else 0.0          # serve 7.2.0
        assert serve.answer_confidence(o, False) == old
        assert serve.answer_confidence(o, True) == C.of_values(tc, rank)
    assert serve.answer_confidence(dict(tile_cons=1.0), True) == 0.99     # no answer_rank logged: rank 1
