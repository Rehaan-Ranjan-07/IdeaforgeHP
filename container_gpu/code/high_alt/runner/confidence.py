"""Compute the confidence of an answer: the probability that the returned position is within 2 PS sigma of the truth.

    confidence = clip(tile_cons, CONF_FLOOR, CONF_CAP)          (answer from coarse rank 1)
    confidence = min(confidence, FALLBACK_CAP)                  (answer from coarse rank 2..topk, cand_fallback)
    no answer position at all (no candidate, error row)         -> NaN (the frame is a plain no_match)

tile_cons (high_alt/runner/tiles.py) is the share of the valid tiles of the photo that, each searched on its own +-250 m around the answer,
vote within 2 PS sigma of it. It is an agreement frequency between independent registrations of different parts of the photo, so it
is already close to a probability, and sigma is the problem statement's own altitude-aware tolerance (sqrt(8^2 + (3 GSD)^2)), so the
same number means the same thing at 100 m and at 3000 m: no altitude, dataset or sensor constant is fitted. The only two constants are
the ends of the range, set by a rule and not by tuning:
  CONF_CAP   0.99  never claim certainty, since a look-alike can fool every tile at once; it equals the pooled hit rate of frames with
                   all tiles agreeing (0.993 on 1810 frames of 4 datasets, 95 % Wilson interval [0.988, 0.996]; the cap lies inside it).
  CONF_FLOOR 0.02  never claim impossibility: the hit rate of frames with consensus <= 0.3 is 1.6 % (2 of 122).
  FALLBACK_CAP 0.5 the candidate was picked among several after rank 1 failed, so its consensus is optimistic; there is too little data
                   to calibrate this (2 answers in 874 frames, both wrong), so it is capped. cand_fallback is on in serve's settings.

Audit (high_alt/CONFIDENCE.md): leave-one-dataset-out on Pokhran 500, Changsha 360, Dahisar 500 and Netherlands 874 (different place, no DEM, older code):
this unfitted rule has Brier 0.021 and ECE 0.024 pooled; logistic / isotonic models fitted on the other datasets, with tile offset spread,
runner-up margin, match score, number of tiles or altitude, were not significantly better (paired bootstrap of the Brier difference
includes 0) and altitude was confounded between datasets (opposite signs), so none is used. Not scored by the evaluation harness
(`confidence` is optional, in [0, 1]); it is for the system's own integrity check.
"""
from __future__ import annotations

import numpy as np

CONF_FLOOR = 0.02
CONF_CAP = 0.99
FALLBACK_CAP = 0.5


def of_values(tile_cons, answer_rank=1, has_answer=True) -> float:
    """Return the confidence from the consensus of the answered position; NaN when there is no answer position."""
    if not has_answer:
        return float("nan")
    c = float(tile_cons) if tile_cons is not None and np.isfinite(tile_cons) else 0.0   # No tile evidence: the floor
    conf = min(max(c, CONF_FLOOR), CONF_CAP)
    if answer_rank is not None and np.isfinite(answer_rank) and answer_rank > 1:
        conf = min(conf, FALLBACK_CAP)
    return round(conf, 3)


def of_row(o: dict) -> float:
    """Return the confidence of one output row of Locator.locate() (keys lat_answer, tile_cons, answer_rank)."""
    la = o.get("lat_answer", o.get("lat", np.nan))
    return of_values(o.get("tile_cons", np.nan), o.get("answer_rank", 1), la is not None and bool(np.isfinite(la)))


def of_frame(d) -> np.ndarray:
    """Return the confidence of every row of a predictions DataFrame, including logs written before this column existed."""
    n = len(d)
    la = d["lat_answer"] if "lat_answer" in d else (d["lat"] if "lat" in d else np.full(n, np.nan))
    tc = d["tile_cons"] if "tile_cons" in d else np.full(n, np.nan)
    rk = d["answer_rank"] if "answer_rank" in d else np.ones(n)
    return np.array([of_values(t, r, bool(np.isfinite(a))) for t, r, a in zip(tc, rk, la)], float)
