"""Golden (characterisation) tests of the low-altitude code: the same seeded inputs as when tests/golden/*.json were produced from the
original bundle code go through the code in this repository and must give the same answers. CPU only: numpy and OpenCV.

If one of these fails, the BEHAVIOUR of the code changed. Fix the code, or, when the change is intended, justify it in the PR and run
scripts/update_golden.py (see tests/golden/README.md).

Named golden_test_*.py so that `python -m unittest discover tests` (stdlib only, run by the guidelines workflow) does not import it.
"""
import hashlib
import json

import goldenlib as G
import pytest

AREAS = sorted(G.CASES)
RULE_SHA256 = "9f62d754c2b2747c3ceaa0a300a2d46b2e9aa45d75f586a176266375bc0df886"


@pytest.fixture(scope="module")
def mods():
    return G.repo_mods()


@pytest.mark.parametrize("area", AREAS)
def test_matches_golden(area, mods):
    expected = json.loads((G.GOLDEN / f"{area}.json").read_text(encoding="utf-8"))
    actual = G.jsonable(G.CASES[area](mods))
    bad = G.mismatches(actual, expected)
    assert not bad, f"{area}: behaviour differs from tests/golden/{area}.json:\n" + "\n".join(bad)


def test_every_golden_file_has_a_case():
    assert sorted(p.stem for p in G.GOLDEN.glob("*.json")) == AREAS


def test_goldens_are_small():
    sizes = [p.stat().st_size for p in G.GOLDEN.iterdir()]
    assert sum(sizes) < 2 * 1024 * 1024
    assert max(sizes) < 1024 * 1024


def test_serve_protocol_transcript():
    expected = (G.GOLDEN / "serve_protocol.txt").read_text(encoding="utf-8")
    assert G.protocol_transcript(G.load_run()) == expected


def test_frozen_rule_file_is_untouched(mods):
    """The rule file is frozen: its exact bytes are pinned, not only the behaviour of the loader."""
    with open(mods.rule_path, "rb") as fh:
        assert hashlib.sha256(fh.read()).hexdigest() == RULE_SHA256
