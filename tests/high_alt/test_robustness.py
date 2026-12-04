"""One bad frame must not stop a run; fewer than 5 valid tiles = no match; the tile-vote docs say 5/9.

Ported to high_alt 7.0.0: imports (ppt.search.tiles -> high_alt.runner.tiles); run_frame.error_row -> runner.serve.localize_one's error path; the doc check reads the 7.0.0 files.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from high_alt.runner import tiles


def _frame_fn(ne):
    return SimpleNamespace(h=1000.0, cam=SimpleNamespace(fx=200.0))


def _vote(monkeypatch, votes):
    monkeypatch.setattr(tiles, "tile_votes", lambda *a, **k: votes)
    return tiles.answer_consensus(_frame_fn, None, (0.0, 0.0), 60.0, (0.0,), anchor=((0.0, 0.0), 0.0))


def test_four_or_fewer_valid_tiles_is_no_match(monkeypatch):
    agree = [[0.0, 0.0, 0.3, 1.5]] * 4                       # all 4 tiles that matched agree with the answer
    o = _vote(monkeypatch, agree)
    assert o["tile_cons"] == 0.0 and o["tile_n"] == 4 and len(o["tile_votes"]) == 4
    o = _vote(monkeypatch, [[0.0, 0.0, 0.3, 1.5]] * 5)       # 5 valid tiles all agreeing: counts
    assert o["tile_cons"] == 1.0 and o["tile_n"] == 5


def test_share_is_taken_over_the_valid_tiles(monkeypatch):
    far = [[500.0, 0.0, 0.3, 1.5]]
    o = _vote(monkeypatch, [[0.0, 0.0, 0.3, 1.5]] * 5 + far * 4)        # 5 of 9 agree
    assert o["tile_cons"] == 5 / 9 and o["tile_n"] == 9
    o = _vote(monkeypatch, [[0.0, 0.0, 0.3, 1.5]] * 4 + far * 5)        # 4 of 9 agree
    assert o["tile_cons"] == 4 / 9


def test_error_row_has_no_answer(tmp_path):
    # v7 run_frame.error_row (a dict row) -> 7.0.0 runner.serve.localize_one, whose error path builds the same row
    # internally and returns None (no_match) with the error logged: no answer, the error text kept, the run goes on
    from high_alt.runner import serve
    logs = []
    state = dict(log=logs.append, cuda=False, pre=None, loc=None, n=0)
    o = serve.localize_one(str(tmp_path / "x.png"), {"filename": "x.png", "alt": "1000"}, state)   # unreadable image
    assert o is None and state["n"] == 1
    text = "\n".join(logs)
    assert "FileNotFoundError" in text and "cannot read" in text and "x.png: error -> no_match" in text


def test_docs_name_the_5_9_bar():
    root = Path(__file__).resolve().parents[2] / "code"
    # v7 scripts/run_frame.py + run_pipeline.sh -> runner/serve.py (SETTINGS) and pipeline_high.py; ppt/search -> runner
    for rel in ("high_alt/runner/serve.py", "high_alt/runner/locate.py", "pipeline_high.py"):
        t = (root / rel).read_text()
        assert "4 of 9" not in t.replace("(>= 4 of 9", "").replace("v0-v5 used 4/9", "") or "5/9" in t, rel
        assert ">= 4 of 9" not in t, rel
