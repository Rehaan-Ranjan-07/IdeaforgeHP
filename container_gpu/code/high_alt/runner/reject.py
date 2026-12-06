"""Apply the refusal rules, which decline a frame whose answer is doubtful.

Default rule `tile`: the consensus of the 3x3 tile votes around the answer (see tiles.py); refuse if consensus < 5/9.
Scoring: error <= 1/2/4/8 sigma -> +10/+6/+3/0, > 8 sigma -> -20, no answer -> 0 (assumed), so refusing beats a wrong answer.

Gap rules use the two best coarse peak scores s1 >= s2 (area.coarse_search):
    relgap   (s1 - s2) / s1   refuse if <= 0.227  (Youden's J on Rajasthan 182 only; transfers across datasets)
    absgap   s1 - s2          refuse if <= 0.023
    off      answer every frame
Edge cases: s1 <= 0 -> refuse; fewer than 2 peaks -> statistic 1 (relgap) or s1 (absgap), i.e. answer.
"""
from __future__ import annotations

import numpy as np

RULES = ("tile", "relgap", "absgap", "off")
COARSE_RULES = ("relgap", "absgap")  # Decided from coarse scores, before the precise check
DEFAULT_RULE = "tile"
THRESHOLDS = dict(tile=5 / 9, relgap=0.227, absgap=0.023)


def coarse_stat(scores, rule: str = DEFAULT_RULE) -> float:
    """Return the refusal statistic from coarse peak scores (any order).

    NaN for "off" and "tile" (tile uses answer_consensus).
    """
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    if rule in ("off", "tile"):
        return float("nan")
    s = np.sort(np.asarray([v for v in scores if np.isfinite(v)], float))[::-1]
    if s.size == 0:
        return float("-inf")                    # No peak: refuse
    s1 = float(s[0])
    s2 = float(s[1]) if s.size > 1 else None
    if rule == "absgap":
        return s1 if s2 is None else s1 - s2
    if s1 <= 0:
        return float("-inf")
    return 1.0 if s2 is None else (s1 - s2) / s1


def threshold(rule: str = DEFAULT_RULE, thr: float | None = None) -> float:
    """Return thr if given, else the rule's default threshold (NaN for "off")."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    if rule == "off":
        return float("nan")
    return float(THRESHOLDS[rule] if thr is None else thr)


def refuse(value: float, rule: str = DEFAULT_RULE, thr: float | None = None) -> bool:
    """Return True to refuse: statistic <= threshold (gap rules), consensus < threshold or NaN (tile), never ("off")."""
    if rule == "off":
        return False
    if rule == "tile":
        return bool(not (value >= threshold(rule, thr) - 1e-9))
    return bool(value <= threshold(rule, thr))


def decide(scores, rule: str = DEFAULT_RULE, thr: float | None = None) -> dict:
    """Return dict(reject_rule, reject_stat, reject_thr, refused). For "tile", `scores` is the consensus number."""
    if rule == "tile":
        v = float(scores) if np.isscalar(scores) else float("nan")
        return dict(reject_rule=rule, reject_stat=v, reject_thr=threshold(rule, thr), refused=refuse(v, rule, thr))
    v = coarse_stat(scores, rule)
    return dict(reject_rule=rule, reject_stat=v, reject_thr=threshold(rule, thr), refused=refuse(v, rule, thr))
