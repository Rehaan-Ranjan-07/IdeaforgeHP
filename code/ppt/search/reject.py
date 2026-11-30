"""Refusal rules: decline a frame whose answer is doubtful.

THIS REPOSITORY (relgap pipeline, 29 Nov 2026): the default is `relgap`, refuse if (s1 - s2) / s1 <= 0.197 of the two
best coarse scores (default since 28 Nov 2026, was 0.227; see "Older rules" below). `tile` stays available with --reject tile.

Tile rule (the default of the parent working copy, 27 Nov 2026): `tile`, tile consensus of the answer (ppt.search.tiles): the flattened photo is cut into 3 x 3
tiles, each tile searches +-250 m around the answer on its own, and the frame is answered only if at least 4 of the 9
tile votes land within 2 sigma of the answer (refuse if consensus < 4/9). Unlike the gap rules below it is measured
AFTER the precise check, on the answer itself. Tested on the same runs (only the refusal decision changed; % of max score):
        Rajasthan 500-2000 m (290)   relgap 61.7% (4 wrong answered, 59 refused) -> tile 73.2% (1 wrong, 30 refused)
        Changsha 700-1500 m (240)    relgap 24.0% (37 wrong, 67 refused)         -> tile 57.5% (3 wrong, 86 refused)
  4/9 was the best bar on Rajasthan 182 (800-2000 m); Rajasthan 108 (500-800 m) and Changsha were not used to choose it.
  2 sigma was chosen over the pre-set 1.5 sigma after seeing all three sets (+24 / +42 points). Details:
  reports/tile_consensus_report.md, runs/tile_consensus/.

Older rules, from the coarse CFOG scores: decline a frame when the best coarse candidate barely beats the runner-up.

Scoring of the competition: error <= 1/2/4/8 sigma -> +10/+6/+3/0 points, more than 8 sigma -> -20, no answer -> 0
(assumed). A wrong answer therefore costs more than refusing, so frames whose answer is doubtful are refused.

Statistic (s1 >= s2 = the two best coarse-search peak scores of the frame, ppt.search.area.coarse_search):
    relgap             relative gap (s1 - s2) / s1      refuse if <= 0.197 (default; was 0.227)
    absgap             absolute gap  s1 - s2            refuse if <= 0.023
    off                answer every frame
Where the thresholds come from (docs: reports/rejection_rule_record.md, reports/rejection_rule_report.md):
  * fitted on Rajasthan 182 (800-2000 m, start 1-5 km off, 5 km search, base CFOG, 16 candidates) only.
    0.227 is Youden's J point of the relative gap there (max true-positive rate - false-positive rate for "refuse a
    wrong frame") and also the points-aware choice (catch >= 80% of the wrong frames, maximum points).
  * the default was lowered to 0.197 on 28 Nov 2026 (commit 78de434), near the points optimum on Rajasthan; on
    Changsha 360 0.197 and 0.227 score about the same (0.380 vs ~0.38; design_decisions/changsha_all_runs_report.md).
    The numbers below were measured at 0.227. Pass --reject-thr 0.227 to get the old rule.
  * applied UNCHANGED to the other datasets (score before -> after, at 0.227):
        Rajasthan 182 (fit set)            0.361 -> 0.551   wrong answers 29 -> 1
        Changsha 360  (unseen, synthetic)   0.397 -> 0.676   wrong answers 62 -> 0
        Netherlands 874 (unseen, optical)   0.737 -> 0.883   wrong answers 73 -> 0
        Rajasthan 182, sobel5 + top 4       0.404 -> 0.536   wrong answers 26 -> 0  (this pipeline's own run)
  * the relative gap transfers across datasets whose score levels differ; the absolute gap (0.023, same fit) does
    less well (0.553 / 0.647 / 0.872).
Edge cases: s1 <= 0 (nothing correlates) -> refuse; fewer than 2 peaks (no rival at all) -> statistic = 1 (relgap) or
s1 (absgap), i.e. answer.
"""
from __future__ import annotations

import numpy as np

RULES = ("tile", "relgap", "absgap", "off")
COARSE_RULES = ("relgap", "absgap")   # decided from the coarse scores, before the precise check
DEFAULT_RULE = "relgap"   # relgap pipeline repository (29 Nov 2026)
THRESHOLDS = dict(tile=4 / 9, relgap=0.197, absgap=0.023)


def coarse_stat(scores, rule: str = DEFAULT_RULE) -> float:
    """The refusal statistic from the coarse peak scores (any order). NaN for rule "off" and "tile" (the tile statistic
    is the consensus of the answer, ppt.search.tiles.answer_consensus)."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    if rule in ("off", "tile"):
        return float("nan")
    s = np.sort(np.asarray([v for v in scores if np.isfinite(v)], float))[::-1]
    if s.size == 0:
        return float("-inf")                    # no peak at all -> refuse
    s1 = float(s[0])
    s2 = float(s[1]) if s.size > 1 else None
    if rule == "absgap":
        return s1 if s2 is None else s1 - s2
    if s1 <= 0:
        return float("-inf")
    return 1.0 if s2 is None else (s1 - s2) / s1


def threshold(rule: str = DEFAULT_RULE, thr: float | None = None) -> float:
    """The threshold to use: thr if given, else the default of the rule (NaN for "off")."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    if rule == "off":
        return float("nan")
    return float(THRESHOLDS[rule] if thr is None else thr)


def refuse(value: float, rule: str = DEFAULT_RULE, thr: float | None = None) -> bool:
    """True = refuse the frame. Gap rules: statistic <= threshold. tile: consensus < threshold (4/9 = 4 of 9 tiles
    agreeing is enough; NaN = no tile could be matched -> refuse). Never refuses with rule "off"."""
    if rule == "off":
        return False
    if rule == "tile":
        return bool(not (value >= threshold(rule, thr) - 1e-9))
    return bool(value <= threshold(rule, thr))


def decide(scores, rule: str = DEFAULT_RULE, thr: float | None = None) -> dict:
    """Gap rules: coarse scores -> dict(reject_rule, reject_stat, reject_thr, refused). For rule "tile" pass the tile
    consensus as `scores` (a number)."""
    if rule == "tile":
        v = float(scores) if np.isscalar(scores) else float("nan")
        return dict(reject_rule=rule, reject_stat=v, reject_thr=threshold(rule, thr), refused=refuse(v, rule, thr))
    v = coarse_stat(scores, rule)
    return dict(reject_rule=rule, reject_stat=v, reject_thr=threshold(rule, thr), refused=refuse(v, rule, thr))
