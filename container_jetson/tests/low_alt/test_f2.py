"""low_alt 2.0.0 (F''): settings, reach NMS, X4 with the BIC accept, inlier pairs, the finalised preprocessing's MaDCoW shim,
prep_v2's GEOLOC_PREP_FINAL checks, the manifest check. CPU only, no weights (a few seconds).

    cd <container_jetson>/tests/low_alt && python -m pytest -q test_f2.py
"""
import json
import math
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from low_alt import f2 as F2

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code")
FINAL = os.path.join(CODE, "low_alt", "third_party", "final_prep")


def run_py(src, env=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith("GEOLOC_")}
    e.update(env or {}, PYTHONPATH=CODE, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-c", textwrap.dedent(src)], env=e, capture_output=True, text=True)


# ---------------------------------------------------------------------------------------------------- settings
def test_settings_f2_default_and_legacy_switch(monkeypatch):
    monkeypatch.delenv("GEOLOC_LOW_MODE", raising=False)
    s = F2.settings()
    assert s["mode"] == "f2" and s["answer"] == "x3_valid" and s["x3_early_stop_inliers"] == 30
    assert s["nms_reach"] == {"on": True, "max_alt_m": 250.0} and s["x4"]["on"] and s["samf"] == "d1"
    monkeypatch.setenv("GEOLOC_LOW_MODE", "legacy")
    s = F2.settings()
    assert (s["mode"], s["answer"], s["x3_early_stop_inliers"], s["samf"], s["prep"]) == ("legacy", "frozen_rule", 0, "paper", None)
    assert not s["nms_reach"]["on"] and not s["x4"]["on"]
    monkeypatch.setenv("GEOLOC_LOW_MODE", "nope")
    with pytest.raises(ValueError):
        F2.settings()


def test_constants_and_rule_untouched():
    """1.x constants stay byte-identical (SHA-256 recorded in the 1.0.0 changelog entry)."""
    import hashlib
    d = os.path.join(CODE, "low_alt")
    h = lambda p: hashlib.sha256(open(os.path.join(d, p), "rb").read()).hexdigest()  # noqa: E731
    assert h("constants.json").startswith("61d8a18c") and h(os.path.join("rule", "frozen_R2na_x3.json")).startswith("80562edd")


# -------------------------------------------------------------------------------------------------- reach NMS
def test_nms_reach_matches_reference_and_differs_from_one_tile_nms():
    from low_alt import serve_support as S
    rs = np.random.RandomState(1)
    xy = rs.uniform(0, 1000, (400, 2))
    T, margin = 200.0, 0.25
    got = F2.nms_reach(xy, margin * T, 30)
    ref, alive = [], np.ones(len(xy), bool)
    for j in range(len(xy)):
        if alive[j]:
            ref.append(j)
            alive &= (np.abs(xy[:, 0] - xy[j, 0]) > margin * T) | (np.abs(xy[:, 1] - xy[j, 1]) > margin * T)
            if len(ref) == 30:
                break
    assert list(got) == ref
    assert not np.array_equal(got, S.nms(xy, 1.0 * T, k=30))                 # keeps more, closer tiles than the 1-tile rule
    assert F2.nms_reach(xy[:0], 1.0, 5).size == 0


