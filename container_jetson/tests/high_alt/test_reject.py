"""The refusal rule (ppt/search/reject.py) and its use in scripts/evaluate.py.

Ported to high_alt 7.0.0: imports (ppt.search.reject -> high_alt.runner.reject); the scripts/evaluate.py test is skipped (not ported).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

from high_alt.runner import reject


def test_defaults_are_the_validated_thresholds():
    assert reject.DEFAULT_RULE == "tile"
    assert reject.threshold("tile") == pytest.approx(5 / 9)
    assert reject.threshold("relgap") == 0.227 and reject.threshold("absgap") == 0.023
    assert np.isnan(reject.threshold("off"))


def test_relative_and_absolute_gap():
    s = [0.20, 0.15, 0.14, 0.10]
    assert reject.coarse_stat(s, "relgap") == pytest.approx(0.25)
    assert reject.coarse_stat(s, "absgap") == pytest.approx(0.05)
    assert reject.coarse_stat(list(reversed(s)), "relgap") == pytest.approx(0.25)     # order does not matter
    assert np.isnan(reject.coarse_stat(s, "off"))


def test_refuse_at_and_below_the_threshold():
    assert reject.refuse(0.227, "relgap") and reject.refuse(0.10, "relgap")
    assert not reject.refuse(0.2271, "relgap")
    assert reject.refuse(0.30, "relgap", thr=0.30) and not reject.refuse(0.30, "relgap", thr=0.29)
    assert reject.refuse(0.023, "absgap") and not reject.refuse(0.024, "absgap")
    assert not reject.refuse(-1.0, "off")


def test_edge_cases():
    assert reject.decide([0.15], "relgap")["refused"] is False               # no rival at all: answer
    assert reject.coarse_stat([0.15], "relgap") == 1.0
    assert reject.decide([], "relgap")["refused"] is True                    # no peak: refuse
    assert reject.decide([-0.1, -0.2], "relgap")["refused"] is True          # nothing correlates: refuse
    assert reject.decide([0.2, np.nan, 0.1], "relgap")["reject_stat"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        reject.coarse_stat([0.2, 0.1], "bogus")


def test_decide_fields():
    d = reject.decide([0.129, 0.0986, 0.0965], "relgap")                       # frame ed42c3 of the smoke set
    assert set(d) == {"reject_rule", "reject_stat", "reject_thr", "refused"}
    assert d["reject_stat"] == pytest.approx(0.2357, abs=1e-3) and d["refused"] is False


@pytest.mark.skip(reason="scripts/evaluate.py (youden / auc) is not ported to high_alt 7.0.0 (development only, "
                         "high_alt/CHANGELOG.md 'Not ported'); nothing replaces it in the container")
def test_evaluate_youden_and_auc():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from evaluate import auc, youden
    stat = np.array([0.05, 0.10, 0.20, 0.30, 0.60, 0.70])
    wrong = np.array([True, True, False, False, False, False])
    right = ~wrong
    j, t, tpr, fpr = youden(stat, right, wrong)
    assert (j, t, tpr, fpr) == (1.0, 0.10, 1.0, 0.0)
    assert auc(stat, right, wrong) == 1.0


def test_tile_rule_answers_from_5_of_9():
    assert not reject.refuse(5 / 9, "tile")                    # exactly 5 of 9 agreeing: answer (code_v6 bar; v0-v5 4/9)
    assert not reject.refuse(np.mean([True] * 5 + [False] * 4), "tile")
    assert reject.refuse(4 / 9, "tile") and reject.refuse(0.0, "tile")
    assert not reject.refuse(5 / 8, "tile")                    # fewer tiles matched: share counts
    assert reject.refuse(float("nan"), "tile")                 # no tile matched: refuse
    assert reject.refuse(5 / 9, "tile", thr=6 / 9) and not reject.refuse(5 / 9, "tile", thr=5 / 9)
    d = reject.decide(5 / 9, "tile")
    assert d["refused"] is False and d["reject_stat"] == pytest.approx(5 / 9) and d["reject_rule"] == "tile"
    assert np.isnan(reject.coarse_stat([0.2, 0.1], "tile"))   # not a coarse-score rule
