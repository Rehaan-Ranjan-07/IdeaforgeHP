"""low_alt 2.0.0 = F'' on D's side: settings, reach NMS, X4 pose with the BIC accept.

Port of final_low_jet/code (kit/ours/code/eval/x4_pose.py + final/x4_bic.py, x3_rerank.py's early stop, q04_vote_cfog.py's
GEOLOC_NMS_REACH). The numbers are the Drive's, unchanged. Settings come from f2.json; GEOLOC_LOW_MODE=legacy|f2 overrides
its mode, and legacy turns every F'' part off (the 1.x pipeline, constants.json and rule/ as they were).

scipy is imported inside functions (see low_alt/__init__.py).
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def settings():
    """f2.json with the mode override applied. Legacy: every part off."""
    s = json.load(open(os.path.join(HERE, "f2.json")))
    mode = os.environ.get("GEOLOC_LOW_MODE", s["mode"]).strip().lower()
    if mode not in ("f2", "legacy"):
        raise ValueError(f"GEOLOC_LOW_MODE={mode!r}: expected f2 or legacy")
    s["mode"] = mode
    if mode == "legacy":
        s.update(nms_reach={"on": False, "max_alt_m": 0.0}, x3_early_stop_inliers=0, answer="frozen_rule",
                 x4={"on": False}, samf="paper", prep=None, b={"on": False})
    elif "GEOLOC_LOW_B" in os.environ:
        s["b"] = dict(s["b"], on=os.environ["GEOLOC_LOW_B"] == "1")
    if "GEOLOC_B_START" in os.environ and s.get("b"):
        if os.environ["GEOLOC_B_START"] not in ("lazy", "eager"):
            raise ValueError(f"GEOLOC_B_START={os.environ['GEOLOC_B_START']!r}: expected lazy or eager")
        s["b"] = dict(s["b"], start=os.environ["GEOLOC_B_START"])
    if "GEOLOC_B_OVERLAP" in os.environ and s.get("b"):
        s["b"] = dict(s["b"], overlap=os.environ["GEOLOC_B_OVERLAP"] == "1")
    return s


def nms_reach(xy, radius, k):
    """Greedy NMS in score order (xy sorted best first), Chebyshev box: a tile is suppressed only if its centre lies inside an
    already kept tile's CFOG reach (|dE|, |dN| <= radius = cfog_margin x tile side). q04_vote_cfog.search, GEOLOC_NMS_REACH=1."""
    alive = np.ones(len(xy), bool)
    keep = []
    for j in range(len(xy)):
        if not alive[j]:
            continue
        keep.append(j)
        if len(keep) == k:
            break
        alive &= np.maximum(np.abs(xy[:, 0] - xy[j, 0]), np.abs(xy[:, 1] - xy[j, 1])) > radius
    return np.array(keep, int)


