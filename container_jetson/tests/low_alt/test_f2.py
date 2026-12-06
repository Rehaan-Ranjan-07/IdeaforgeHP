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
    assert h("constants.json").startswith("61d8a18c") and h(os.path.join("rule", "frozen_R2na_x3.json")).startswith("94713c66")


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


# --------------------------------------------------------------------------------------------------------- X4
CFG = dict(prior_deg=3.0, prior_h_frac=0.15, f_scale_px=2.0, min_points=18)


def _scene(w_deg, pos, noise_px, seed=0, n=80, alt=250.0, g=0.5):
    """Matched points made by the X4 forward model: reported-attitude ground points G_rep, true attitude error w_deg, camera at pos."""
    rs = np.random.RandomState(seed)
    q_w = q_h = 320
    oe, on = 12.0, -7.0
    pq = np.column_stack([rs.uniform(10, 310, n), rs.uniform(10, 310, n)])
    G = np.column_stack(F2.to_world(pq[:, 0], pq[:, 1], oe, on, g, q_w, q_h))
    d = np.column_stack([G, np.full(n, -alt)]) @ F2._rotvec(np.radians(w_deg)).T
    t = alt / -d[:, 2]
    M = np.column_stack([pos[0] + t * d[:, 0], pos[1] + t * d[:, 1]])
    ce, cn, sw, sh = 5.0, 3.0, 512, 512
    ps = np.column_stack([(M[:, 0] - ce) / g + (sw - 1) / 2, (sh - 1) / 2 - (M[:, 1] - cn) / g]) + rs.normal(0, noise_px, (n, 2))
    return pq, ps, dict(g=g, q_w=q_w, q_h=q_h, crop=(ce, cn, sw, sh), axis_offset=(oe, on), alt=alt)


def _x3_position(pq, ps, sc):
    """What the similarity fit gives: the query centre's matched map position minus the reported-attitude offset."""
    ce, cn, sw, sh = sc["crop"]
    g = sc["g"]
    c = np.array([(sc["q_w"] - 1) / 2, (sc["q_h"] - 1) / 2])
    A = np.column_stack([pq - c, np.ones(len(pq))])
    sol = np.linalg.lstsq(A, ps, rcond=None)[0]
    px, py = sol[2]
    e, n = F2.to_world(px, py, ce, cn, g, sw, sh)
    return e - sc["axis_offset"][0], n - sc["axis_offset"][1]


def test_x4_accepts_a_real_attitude_error_and_moves_the_position_toward_the_truth():
    pos = (40.0, -25.0)
    for seed in range(3):
        pq, ps, sc = _scene(w_deg=(2.0, -1.5, 0.5), pos=pos, noise_px=0.3, seed=seed)
        x3 = _x3_position(pq, ps, sc)
        e, n, info = F2.x4_bic(pq, ps, sc["g"], sc["q_w"], sc["q_h"], sc["crop"], sc["axis_offset"], sc["alt"], x3, CFG)
        assert info["x4_accepted"] == 1 and info["x4_success"]
        # the 3 deg prior keeps the free fit from taking the whole 2.5 deg error: measured 11.4 m (X3) -> about 6.5 m
        assert math.hypot(e - pos[0], n - pos[1]) < 0.7 * math.hypot(x3[0] - pos[0], x3[1] - pos[1])


def test_x4_never_moves_a_consistent_answer_by_more_than_the_noise():
    """With no attitude error the median-RMS BIC test can still accept (its statistic is noisy: 1 of 3 seeds at 0.5 px), but the
    free fit then sits on top of the fixed one, so the position barely moves. Same numbers as the source's x4_bic.py (checked
    against it on 24 synthetic frames: identical decisions and positions to 1e-9)."""
    pos = (40.0, -25.0)
    for seed in range(6):
        pq, ps, sc = _scene(w_deg=(0.0, 0.0, 0.0), pos=pos, noise_px=0.5, seed=seed)
        x3 = _x3_position(pq, ps, sc)
        e, n, info = F2.x4_bic(pq, ps, sc["g"], sc["q_w"], sc["q_h"], sc["crop"], sc["axis_offset"], sc["alt"], x3, CFG)
        assert math.hypot(e - x3[0], n - x3[1]) < 1.0, info
        if not info["x4_accepted"]:
            assert (e, n) == x3


def test_x4_too_few_points_keeps_x3():
    pq, ps, sc = _scene(w_deg=(2.0, 0, 0), pos=(0.0, 0.0), noise_px=0.3, n=10)
    e, n, info = F2.x4_bic(pq, ps, sc["g"], sc["q_w"], sc["q_h"], sc["crop"], sc["axis_offset"], sc["alt"], (1.0, 2.0), CFG)
    assert (e, n) == (1.0, 2.0) and info["x4_accepted"] == 0


# ------------------------------------------------------------------------------------- X3 fit keeps the inlier pairs
def test_fit_similarity_returns_inlier_pairs_and_same_decision():
    pytest.importorskip("cv2")
    from low_alt.locate import _fit_similarity
    rs = np.random.RandomState(3)
    pq = rs.uniform(0, 320, (120, 2))
    th, sc, t = math.radians(5), 1.05, np.array([40.0, 60.0])
    R = sc * np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    ps = pq @ R.T + t + rs.normal(0, 0.5, pq.shape)
    ps[:30] += rs.uniform(-200, 200, (30, 2))                                  # outliers
    x3 = json.load(open(os.path.join(CODE, "low_alt", "constants.json")))["x3"]
    fit = _fit_similarity(pq, ps, None, (320, 320), (512, 512), x3)
    assert "centre_px" in fit and fit["inliers"] >= 80
    ipq, ips = fit["_inl"]
    assert len(ipq) == len(ips) == fit["inliers"]
    assert np.abs(ips - (ipq @ R.T + t)).max() < 4.0 * 1.5                     # they are the inliers (within the 4 px threshold)


# ----------------------------------------------------------------------------- finalised preprocessing: MaDCoW shim
def test_final_prep_madcow_is_the_torch_free_port():
    r = run_py(f"""
        import sys
        sys.path.insert(0, {FINAL!r})
        import tirpp.madcow as m
        from low_alt import madcow_np
        assert m.MaDCoWWarper is madcow_np.MaDCoWWarper
        assert "torch" not in sys.modules, "the shim must not import torch"
        print("ok")
    """)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr


def test_final_prep_has_no_torch_madcow_and_keeps_the_patched_tolerance():
    src = open(os.path.join(FINAL, "dem_block.py")).read()
    assert "INVERT_TOL_PX = 0.05" in src
    assert "import torch" not in open(os.path.join(FINAL, "tirpp", "madcow.py")).read()


def test_final_prep_order_is_restormer_first_at_every_altitude():
    """4.0.0: sensor fix -> Restormer -> MaDCoW for every frame (no 500 m switch); madcow_first is the old high branch."""
    pytest.importorskip("cv2")
    r = run_py(f"""
        import sys, types
        import numpy as np
        sys.path.insert(0, {FINAL!r})
        import main
        def make(order):
            pp = object.__new__(main.Preprocessor)
            calls = []
            mask = np.ones((256, 320), bool)
            pp.order, pp.high_sensor_fix, pp.wallis = order, True, True
            pp.prep = types.SimpleNamespace(day_night=lambda x: ("day", 1000.0),
                                            devignette=lambda x, dn: (calls.append("fix"), x)[1], destripe=lambda x: x,
                                            restore=lambda x, valid=None: (calls.append("restormer"), x)[1])
            W = types.SimpleNamespace(mask=mask, prepare=lambda x: None, undistort=lambda x: (calls.append("madcow"), x)[1])
            pp._warper = lambda meta: W
            return pp, calls
        raw = (np.random.RandomState(0).rand(256, 320) * 1000 + 20000).astype(np.uint16)
        try:
            main.Preprocessor(weights_dir="/nonexistent", order="auto")
        except ValueError:
            pass
        else:
            raise AssertionError("bad order accepted")
        for alt in (100.0, 499.0, 500.0, 740.0):
            pp, calls = make("restormer_first")
            assert pp.pixels(raw, dict(alt=alt))["branch"] == "low" and calls == ["fix", "restormer", "madcow"], (alt, calls)
        pp, calls = make("madcow_first")
        assert pp.pixels(raw, dict(alt=100.0))["branch"] == "high" and calls == ["fix", "madcow", "restormer"], calls
        import inspect
        assert inspect.signature(main.Preprocessor).parameters["order"].default == "restormer_first"
        print("ok")
    """)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr + r.stdout


# ------------------------------------------------------------------------------------------ prep_v2 FINAL checks
def test_prep_v2_final_needs_wallis_match_and_no_own_madcow():
    base = {"GEOLOC_PREP": "v2", "GEOLOC_PREP_FINAL": FINAL, "GEOLOC_PREP_WALLIS": "match"}
    ok = run_py("from low_alt import prep_v2; print(prep_v2.FINAL == %r)" % FINAL, base)
    assert ok.returncode == 0 and "True" in ok.stdout, ok.stderr
    for bad in ({"GEOLOC_PREP_MADCOW": "1"}, {"GEOLOC_PREP_THERMAL": "1"}, {"GEOLOC_PREP_WALLIS": "off"}):
        r = run_py("import low_alt.prep_v2", dict(base, **bad))
        assert r.returncode != 0 and "GEOLOC_PREP_FINAL" in r.stderr, bad
    r = run_py("import low_alt.prep_v2", {"GEOLOC_PREP_FINAL": FINAL})
    assert r.returncode != 0 and "needs GEOLOC_PREP=v2" in r.stderr


# --------------------------------------------------------------------------------------------- manifest check
def test_manifest_samf_mismatch_is_refused(tmp_path):
    pytest.importorskip("cv2")
    from low_alt.locate import Localizer
    f2 = F2.settings()
    Localizer._check_manifest(str(tmp_path), f2)                               # no manifest: nothing to check
    (tmp_path / "map_manifest.json").write_text(json.dumps({"retrieval": {"samf": "d1"}}))
    Localizer._check_manifest(str(tmp_path), dict(f2, samf="d1"))
    with pytest.raises(RuntimeError, match="built with the d1 SAMF"):
        Localizer._check_manifest(str(tmp_path), dict(f2, samf="paper", mode="legacy"))
    (tmp_path / "map_manifest.json").write_text(json.dumps({"versions": {}}))   # a 1.x manifest = the paper's SAMF
    Localizer._check_manifest(str(tmp_path), dict(f2, samf="paper", mode="legacy"))
    with pytest.raises(RuntimeError, match="built with the paper SAMF"):
        Localizer._check_manifest(str(tmp_path), dict(f2, samf="d1"))


def test_final_prep_weights_folder_is_assembled_when_only_the_checkpoint_is_given(tmp_path):
    """models/low_alt/thermal/ may hold only restormer_thermal_merged.pth: prep_v2 links the vendored camera_maps.npz beside it."""
    ck = tmp_path / "thermal" / "restormer_thermal_merged.pth"
    ck.parent.mkdir()
    ck.write_bytes(b"x")
    r = run_py(f"""
        import os, sys, types
        from low_alt import prep_v2
        seen = {{}}
        fake = types.ModuleType("bridge")
        def load(weights_dir, dem, dem_type):
            seen["files"] = sorted(os.listdir(weights_dir)); seen["real"] = os.path.realpath(os.path.join(weights_dir, "camera_maps.npz"))
            return types.SimpleNamespace(pp="pp")
        fake.load = load
        sys.modules["bridge"] = fake
        print(prep_v2._final(), seen["files"], os.path.basename(seen["real"]))
    """, {"GEOLOC_PREP": "v2", "GEOLOC_PREP_FINAL": FINAL, "GEOLOC_PREP_WALLIS": "match", "GEOLOC_PREP_THERMAL_CKPT": str(ck)})
    assert r.returncode == 0 and "['camera_maps.npz', 'restormer_thermal_merged.pth'] camera_maps.npz" in r.stdout, r.stderr + r.stdout


# ------------------------------------------------------------------------------------------------- E0 (2.1.0)
def test_e0_matches_f2_combine_rules():
    sg = 20.0
    D, Bn = (100.0, 100.0), dict(status="ok", est_e=110.0, est_n=100.0)
    far = dict(status="ok", est_e=500.0, est_n=100.0)
    assert F2.e0(True, D, Bn, sg) == ("agree", D)                              # both, within 2 sigma -> D's position
    assert F2.e0(True, D, far, sg) == ("refuse", None)                         # both, disagree -> refuse
    assert F2.e0(True, D, None, sg) == ("D", D)
    assert F2.e0(True, D, dict(status="no_match"), sg) == ("D", D)
    assert F2.e0(False, D, Bn, sg) == ("B+D", D)                               # only B, D's CFOG position agrees -> D's
    assert F2.e0(False, D, far, sg) == ("B", (500.0, 100.0))                   # only B, disagrees -> B's position
    assert F2.e0(False, None, far, sg) == ("B", (500.0, 100.0))
    assert F2.e0(False, D, None, sg) == ("none", None)
    assert F2.e0(True, D, Bn, sg, k_sigma=0.1) == ("refuse", None)             # the 2 sigma radius is a parameter


def test_b_settings_and_legacy(monkeypatch):
    monkeypatch.delenv("GEOLOC_LOW_B", raising=False)
    monkeypatch.delenv("GEOLOC_B_OVERLAP", raising=False)
    monkeypatch.delenv("GEOLOC_LOW_MODE", raising=False)
    assert F2.settings()["b"]["on"] and F2.settings()["b"]["budget_s"] == 8.5
    monkeypatch.setenv("GEOLOC_LOW_B", "0")
    assert not F2.settings()["b"]["on"]
    monkeypatch.setenv("GEOLOC_LOW_B", "1"); monkeypatch.setenv("GEOLOC_B_OVERLAP", "0")
    assert F2.settings()["b"]["on"] and not F2.settings()["b"]["overlap"]
    monkeypatch.setenv("GEOLOC_LOW_MODE", "legacy")
    assert not F2.settings()["b"]["on"]


FAKE_WORKER = '''
import os, pickle, struct, sys, time
OUT = os.fdopen(os.dup(1), "wb", buffering=0); sys.stdout = sys.stderr
def send(o):
    b = pickle.dumps(o, protocol=4); OUT.write(struct.pack(">I", len(b)) + b)
def recv():
    h = sys.stdin.buffer.read(4)
    if len(h) < 4: return None
    return pickle.loads(sys.stdin.buffer.read(struct.unpack(">I", h)[0]))
send({"ready": True})
while True:
    r = recv()
    if r is None or r.get("quit"): break
    time.sleep(r.get("sleep", 0))
    send({"status": "ok", "est_e": r["search_e"] + 1.0, "est_n": r["search_n"], "echo": float(r["mask"].sum())})
'''


def test_b_client_protocol_with_a_fake_worker(tmp_path, monkeypatch):
    import time
    w = tmp_path / "worker.py"
    w.write_text(FAKE_WORKER)
    monkeypatch.setenv("GEOLOC_B_WORKER", str(w))
    import importlib
    from low_alt import b_client
    importlib.reload(b_client)
    c = b_client.BClient("cfg.json", ["a.tif"], start_timeout_s=30)
    try:
        req = dict(search_e=10.0, search_n=20.0, mask=np.ones((4, 4), bool))
        assert c.submit(req)
        rep = c.collect(10)
        assert rep["status"] == "ok" and rep["est_e"] == 11.0 and rep["echo"] == 16.0
        assert c.submit(dict(req, sleep=2.0)) and c.collect(0.3) is None and c.pending     # too slow: no reply this frame
        assert c.submit(req) and c.collect(10)["status"] == "ok"                           # the stale reply is dropped, the next works
        assert c.collect(0.1) is None                                                      # nothing pending
    finally:
        c.close()


def test_b_client_start_failure_raises(tmp_path, monkeypatch):
    w = tmp_path / "bad.py"
    w.write_text("import sys; sys.exit(3)")
    monkeypatch.setenv("GEOLOC_B_WORKER", str(w))
    import importlib
    from low_alt import b_client
    importlib.reload(b_client)
    with pytest.raises(RuntimeError, match="did not start"):
        b_client.BClient("cfg.json", ["a.tif"], start_timeout_s=10)


def test_vendored_b_backend_imports_are_complete():
    """Every module B's worker imports is in third_party/b_backend (a clean interpreter with only B's folders on the path)."""
    pytest.importorskip("torch")
    b = os.path.join(CODE, "low_alt", "third_party", "b_backend")
    r = run_py(f"""
        import sys
        sys.path.insert(0, {os.path.join(b, 'samf_cfog')!r}); sys.path.insert(0, {os.path.join(b, 'stubs')!r})
        import pipeline.locate as L
        from pipeline.embedders import INPUT_PX
        from pipeline.fusion import fuse_scores, hits_from_scores
        from pipeline.settings import PipeConfig, search_lists
        from prep.config import PrepConfig, b_import
        from prep.tiles import SatMap
        c = PipeConfig(); b_import(PrepConfig()); 
        from pipeline.settings import a_import; a_import(c)
        from geoloc import cfog, multicrop
        from ppt.area import features
        from ppt.dense import match_dense, block_agreement
        from ppt.scoring import ps_sigma
        from pipeline.build_index import grid_keys, size_files
        import pandas
        assert pandas.__file__.endswith("stubs/pandas.py"), pandas.__file__      # the image has no pandas: B must get the stub
        third = sorted({{m.split(".")[0] for m in sys.modules}} - set(sys.stdlib_module_names) - {{"pipeline", "ppt", "prep", "geoloc", "tirpp", "pandas"}})
        print("ok", [t for t in third if not t.startswith("_")])
    """)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-1500:]
    # start-up needs only what the image has (requirements.txt): numpy, cv2, torch (+ scipy / rasterio / pyproj later)
    assert set(eval(r.stdout.split("ok", 1)[1].strip())) <= {"cv2", "cython_runtime", "numpy", "torch", "torchgen", "typing_extensions"}, r.stdout


# ------------------------------------------------------------------------------------- B start: lazy + wait on start (3.4.0), eager (3.3.0) on request
def test_b_start_defaults_to_lazy_with_wait_and_eager_stays_selectable(monkeypatch):
    monkeypatch.delenv("GEOLOC_B_START", raising=False)
    s = F2.settings()["b"]
    assert s["start"] == "lazy" and s["wait_on_start"] is True                 # 3.4.0: B never loads for high-altitude frames
    monkeypatch.setenv("GEOLOC_B_START", "eager")
    assert F2.settings()["b"]["start"] == "eager"
    monkeypatch.setenv("GEOLOC_B_START", "soon")
    with pytest.raises(ValueError):
        F2.settings()


def test_b_eager_start_runs_in_load_before_ready(monkeypatch):
    pytest.importorskip("cv2")
    from low_alt.locate import Localizer
    monkeypatch.setenv("GEOLOC_B_START", "eager")

    class FakeClient:
        dead = False

    started = []
    monkeypatch.setattr(Localizer, "_start_b", lambda self, *a: started.append(1) or FakeClient())
    loc = Localizer.__new__(Localizer)
    f2 = F2.settings()
    loc.b, loc._b_args, loc._b_state = None, (None, None, f2), "idle"
    if loc._b_state == "idle" and f2["b"].get("start", "lazy") == "eager":   # the end of Localizer.load()
        loc._b_boot()
    assert started == [1] and loc._b_state == "ready"
    assert isinstance(loc._b_client(), FakeClient) and started == [1]          # the first low frame gets B at once, no second worker


class _FakeB:
    dead = False

    def __init__(self):
        self.reqs = []

    def submit(self, req):
        self.reqs.append(dict(req))
        return True

    def collect(self, timeout_s):
        return {"status": "ok", "est_e": 1.0, "est_n": 2.0}


def _lazy_localizer(Localizer, start_s):
    """A Localizer at the end of load() with lazy start; _start_b takes start_s seconds and returns a fake B."""
    import time
    loc = Localizer.__new__(Localizer)
    loc.f2 = F2.settings()
    loc.b, loc._b_args, loc._b_state = None, (None, None, loc.f2), "idle"
    fake = _FakeB()

    def fake_start(self, pre, models, f2):
        time.sleep(start_s)
        return fake
    return loc, fake, fake_start


def test_b_lazy_start_first_low_frame_waits_for_b_within_its_budget(monkeypatch):
    """3.4.0: the first low frame starts B and, at its decision, waits for the starting worker, then submits with the time left."""
    import time
    pytest.importorskip("cv2")
    from low_alt.locate import Localizer
    monkeypatch.delenv("GEOLOC_B_START", raising=False)
    loc, fake, fake_start = _lazy_localizer(Localizer, 0.5)
    monkeypatch.setattr(Localizer, "_start_b", fake_start)
    t_start = time.perf_counter()
    assert loc._b_client() is None and loc._b_state == "starting" and loc._b_waits()   # the frame does not block here
    trace = {}
    rep = loc._b_collect({"alt": 200.0}, False, t_start, 30.0, trace)
    assert rep is not None and rep["status"] == "ok" and loc._b_state == "ready"
    assert 0.3 < trace["seconds"]["b_start_wait"] < 2.0
    assert len(fake.reqs) == 1 and 2.0 <= fake.reqs[0]["budget_s"] <= 8.5         # submitted with what is left (<= budget_s)
    assert "b_skipped" not in trace


def test_b_lazy_start_gives_up_waiting_when_the_frame_budget_is_short(monkeypatch):
    """A frame with too little time left does not wait for a starting B: D answers alone, the worker keeps starting."""
    import time
    pytest.importorskip("cv2")
    from low_alt.locate import Localizer
    monkeypatch.delenv("GEOLOC_B_START", raising=False)
    loc, fake, fake_start = _lazy_localizer(Localizer, 1.0)
    monkeypatch.setattr(Localizer, "_start_b", fake_start)
    loc._b_client()
    trace = {}
    t0 = time.perf_counter()
    assert loc._b_collect({"alt": 200.0}, False, time.perf_counter() - 23.0, 30.0, trace) is None   # 7 s left < 4 + 2 + 2
    assert time.perf_counter() - t0 < 0.2 and trace["b_skipped"] == "B still starting" and not fake.reqs


def test_b_is_started_first_thing_in_a_low_frame(monkeypatch):
    """3.4.0: localize_one starts B's worker before preprocessing (here preprocessing raises, B has still been started)."""
    pytest.importorskip("cv2")
    from low_alt.locate import Localizer
    monkeypatch.delenv("GEOLOC_B_START", raising=False)
    started = []
    monkeypatch.setattr(Localizer, "_start_b", lambda self, *a: started.append(1) or _FakeB())
    loc = Localizer.__new__(Localizer)
    loc.f2 = F2.settings()
    loc.b, loc._b_args, loc._b_state = None, (None, None, loc.f2), "idle"
    loc.c, loc.U, loc.multicrop, loc.C = {}, None, None, None

    def boom(*a, **k):
        raise RuntimeError("preprocessing reached")
    monkeypatch.setattr("low_alt.locate._meta_row", boom)
    with pytest.raises(RuntimeError, match="preprocessing reached"):
        loc.localize_one("x.png", {"lat_sc": "27.0", "lon_sc": "71.4", "alt": "200"})
    for _ in range(40):
        if started:
            break
        __import__("time").sleep(0.05)
    assert started == [1] and loc._b_state in ("starting", "ready")


def test_b_never_loads_for_high_altitude_frames(monkeypatch):
    """High-altitude frames go to high_alt only (altitude_router); low_alt's B worker is started by nothing but a low frame."""
    import altitude_router as AR
    pytest.importorskip("cv2")
    from low_alt.locate import Localizer
    monkeypatch.delenv("GEOLOC_B_START", raising=False)
    started = []
    monkeypatch.setattr(Localizer, "_start_b", lambda self, *a: started.append(1) or _FakeB())
    loc = Localizer.__new__(Localizer)
    loc.f2 = F2.settings()
    loc.b, loc._b_args, loc._b_state = None, (None, None, loc.f2), "idle"

    class Low:
        def load(self):
            return loc

        def localize_one(self, image_path, meta, state):
            state._b_client()
            return None

    class High:
        def load(self):
            return "high"

        def localize_one(self, image_path, meta, state):
            return None

    r = AR.AltitudeRouter(high=High(), low=Low(), split_m=750.0)
    for alt in ("800", "1500", "2400"):
        r.localize_one("x.png", {"filename": "x.png", "alt": alt})
    assert not started and loc._b_state == "idle"                              # only high frames: B never started
    r.localize_one("y.png", {"filename": "y.png", "alt": "300"})
    for _ in range(40):
        if loc._b_state == "ready":
            break
        __import__("time").sleep(0.05)
    assert started == [1]                                                      # the first low frame starts it


def test_b_starts_lazily_in_the_background_on_the_first_low_frame(monkeypatch):
    import time
    pytest.importorskip("cv2")
    from low_alt.locate import Localizer
    monkeypatch.setenv("GEOLOC_B_START", "lazy")

    started = []

    class FakeClient:
        dead = False

    def fake_start(self, pre, models, f2):
        started.append(time.monotonic())
        time.sleep(0.4)                                                        # the worker's start-up
        return FakeClient()

    monkeypatch.setattr(Localizer, "_start_b", fake_start)
    loc = Localizer.__new__(Localizer)
    loc.b, loc._b_args, loc._b_state = None, (None, None, F2.settings()), "idle"
    assert loc._b_args[2]["b"]["start"] == "lazy"
    time.sleep(0.2)
    assert not started and loc.b is None                                       # a run of high-altitude frames never calls _b_client
    t0 = time.monotonic()
    assert loc._b_client() is None                                             # the first low frame: does not wait, D answers alone
    assert time.monotonic() - t0 < 0.2 and loc._b_state == "starting"
    assert loc._b_client() is None and len(started) == 1                       # still starting: no second worker
    for _ in range(50):
        if loc._b_state == "ready":
            break
        time.sleep(0.05)
    assert loc._b_state == "ready" and isinstance(loc._b_client(), FakeClient) and len(started) == 1
    off = Localizer.__new__(Localizer)
    off.b, off._b_args, off._b_state = None, (None, None, F2.settings()), "off"
    assert off._b_client() is None and len(started) == 1                       # B off (legacy / GEOLOC_LOW_B=0): never starts


def test_b_start_failure_leaves_d_alone(monkeypatch):
    import time
    pytest.importorskip("cv2")
    from low_alt.locate import Localizer
    monkeypatch.setattr(Localizer, "_start_b", lambda self, *a: None)
    loc = Localizer.__new__(Localizer)
    loc.b, loc._b_args, loc._b_state = None, (None, None, F2.settings()), "idle"
    assert loc._b_client() is None
    for _ in range(50):
        if loc._b_state == "off":
            break
        time.sleep(0.05)
    assert loc._b_state == "off" and loc._b_client() is None


# ---------------------------------------------------------------------------------- GPU cache release (router 1.2.0)
def test_release_gpu_cache_per_frame(monkeypatch):
    import types
    sys.path.insert(0, CODE)
    import altitude_router as ar
    calls = []
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: calls.append(1)))
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.delenv("GEOLOC_EMPTY_CACHE", raising=False)
    ar.release_gpu_cache()
    assert calls == [1]
    monkeypatch.setenv("GEOLOC_EMPTY_CACHE", "0")
    ar.release_gpu_cache()
    assert calls == [1]                                                        # off switch
    monkeypatch.delenv("GEOLOC_EMPTY_CACHE")
    fake.cuda.empty_cache = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    ar.release_gpu_cache()                                                     # never fails a frame
    monkeypatch.delitem(sys.modules, "torch")
    ar.release_gpu_cache()                                                     # torch not loaded: nothing happens


# --------------------------------------------------------------------- 4.0.0: CLAHE removed, D's frames = plain
def test_final_prep_has_no_clahe():
    src = open(os.path.join(FINAL, "main.py")).read()
    assert "clahe" not in src.lower().replace("no clahe", "")             # no call, argument, output or CLI flag
    r = run_py(f"""
        import sys, inspect
        sys.path.insert(0, {FINAL!r})
        import main
        p = inspect.signature(main.Preprocessor).parameters
        assert not any("clahe" in k for k in p), list(p)
        print("ok")
    """)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr


def test_prep_v2_final_frame_values():
    base = {"GEOLOC_PREP": "v2", "GEOLOC_PREP_FINAL": FINAL, "GEOLOC_PREP_WALLIS": "match"}
    ok = run_py("from low_alt import prep_v2; print(prep_v2.FINAL_FRAME)", base)
    assert ok.returncode == 0 and ok.stdout.strip() == "plain", ok.stderr               # default and only value
    ok = run_py("from low_alt import prep_v2; print(prep_v2.FINAL_FRAME)", dict(base, GEOLOC_PREP_FINAL_FRAME="plain"))
    assert ok.returncode == 0 and ok.stdout.strip() == "plain", ok.stderr
    for bad in ("clahe", "wallis"):
        r = run_py("import low_alt.prep_v2", dict(base, GEOLOC_PREP_FINAL_FRAME=bad))
        assert r.returncode != 0 and "GEOLOC_PREP_FINAL_FRAME" in r.stderr, bad


def test_prep_v2_final_frame_picks_the_tiles(tmp_path):
    """plain: retrieval = ortho (no Wallis), match = Wallis ortho; an ortho_clahe key, if any, is ignored."""
    pytest.importorskip("cv2")
    img = tmp_path / "f.png"
    r = run_py(f"""
        import types
        import cv2, numpy as np
        cv2.imwrite({str(img)!r}, np.full((256, 320), 3000, np.uint16))
        from low_alt import prep_v2
        class PP:
            dem = types.SimpleNamespace(heights=lambda meta, anchor: dict(h=200.0, dz=float("nan")))
            def process(self, raw, meta, window=None, gsd=None, anchor=None):
                return dict(mask=np.ones((320, 320), bool), ortho=np.full((320, 320), 0.1, np.float32),
                            ortho_wallis=np.full((320, 320), 0.2, np.float32), ortho_clahe=np.full((320, 320), 0.3, np.float32),
                            branch="low", dem_weight=0.0, dem_mode="flat", h=200.0, times_ms={{}})
        prep_v2._cache["final"] = PP()
        prep_v2._cache["F"] = types.SimpleNamespace(R_nc_from_ps=lambda y, p, r: np.eye(3), Window=lambda *a: a)
        meta = dict(alt=200.0, yaw=0.0, pitch=0.0, roll=0.0, cam_fx=200.0, cam_fy=200.0)
        tile, valid, geo, tile_m = prep_v2._compute_final({str(img)!r}, meta, None)
        print(geo["prep_frame"], float(tile.mean()), float(tile_m.mean()))
    """, {"GEOLOC_PREP": "v2", "GEOLOC_PREP_FINAL": FINAL, "GEOLOC_PREP_WALLIS": "match"})
    assert r.returncode == 0, r.stderr
    out = r.stdout.split()
    assert out[0] == "plain" and abs(float(out[1]) - 0.1) < 1e-6 and abs(float(out[2]) - 0.2) < 1e-6


# ------------------------------------------------------------------------------- 2.2.0: confidence (6 Dec package)
def test_confidence_module_is_the_source_file():
    """low_alt/confidence.py = final/confidence.py of the 6 Dec package (only a vendoring line put before its docstring)."""
    import hashlib
    lines = open(os.path.join(CODE, "low_alt", "confidence.py")).read().splitlines(keepends=True)
    assert lines[0].startswith('"""Vendored verbatim') and lines[2].startswith("Confidence of an F'' answer")
    assert hashlib.sha256("".join(lines[3:]).encode()).hexdigest().startswith("0be2a323b52c797d")


def test_confidence_settings(monkeypatch):
    for k in ("GEOLOC_LOW_MODE", "GEOLOC_X3_CONF", "GEOLOC_LOW_CONF"):
        monkeypatch.delenv(k, raising=False)
    s = F2.settings()
    assert s["confidence"] == {"on": False} and not s["x3_conf"]["on"]          # 2.2.1: off by default, no confidence-only matches
    monkeypatch.setenv("GEOLOC_X3_CONF", "1")
    assert not F2.settings()["x3_conf"]["on"]                                  # the matches serve the confidence alone
    monkeypatch.setenv("GEOLOC_LOW_CONF", "1")
    s = F2.settings()
    assert s["confidence"]["on"] and s["x3_conf"] == {"on": True, "reserve_s": 3.0}
    monkeypatch.setenv("GEOLOC_X3_CONF", "0")
    s = F2.settings()
    assert s["confidence"]["on"] and not s["x3_conf"]["on"]
    monkeypatch.setenv("GEOLOC_LOW_MODE", "legacy")
    monkeypatch.setenv("GEOLOC_X3_CONF", "1")
    s = F2.settings()
    assert not s["confidence"]["on"] and not s["x3_conf"]["on"]                # legacy: every F'' part off


def _source_conf_places(cand_log, alt, cam_fx):
    """x3_rerank.py (6 Dec package) lines for x3_conf_places, verbatim apart from names."""
    from low_alt import confidence as CONF
    conf_inl = [(e_["rank"], e_["inl"]) for e_ in cand_log]
    conf_places = []
    same = 2.0 * math.hypot(8.0, 3.0 * max(float(alt), 100.0) / float(cam_fx))
    fits = [e_ for e_ in cand_log if e_["valid"] and e_.get("e") is not None]
    for e_ in fits:
        if e_.get("confonly"):
            continue
        null = [n_ for k_, n_ in conf_inl if not any(f_["rank"] == k_ and math.hypot(f_["e"] - e_["e"], f_["n"] - e_["n"]) <= same for f_ in fits)]
        l = CONF.log10_nfa_d_frame(e_["inl"], null, len(conf_inl))
        if l is None:
            l = CONF.log10_nfa_d(e_["matches"], e_["inl"], len(conf_inl))
        conf_places.append([e_["e"], e_["n"], round(l, 3)])
    for e_ in fits:
        if e_.get("confonly"):
            null = [n_ for k_, n_ in conf_inl if not any(f_["rank"] == k_ and math.hypot(f_["e"] - e_["e"], f_["n"] - e_["n"]) <= same for f_ in fits)]
            l = CONF.log10_nfa_d_frame(e_["inl"], null, len(conf_inl))
            conf_places.append([e_["e"], e_["n"], round(l if l is not None else CONF.log10_nfa_d(e_["matches"], e_["inl"], len(conf_inl)), 3)])
    return conf_places


def test_x3_conf_places_match_the_source():
    rs = np.random.RandomState(3)
    for trial in range(300):
        n_main = rs.randint(1, 11)
        log = []
        for k in range(rs.randint(n_main, 11)):
            inl = int(rs.choice([0, 3, 8, 15, 22, 40, 120]))
            ent = dict(rank=k, inl=inl, matches=inl + int(rs.randint(0, 200)), valid=bool(inl >= 15 and rs.rand() < 0.8))
            if k >= n_main:
                ent["confonly"] = True
            if ent["valid"]:
                ent.update(e=round(float(rs.choice([0.0, 30.0, 900.0, 2500.0]) + rs.normal(0, 5)), 2), n=round(float(rs.normal(0, 400)), 2))
            log.append(ent)
        alt = float(rs.choice([80.0, 150.0, 400.0, 700.0]))
        assert F2.x3_conf_places(log, alt, 200.27) == _source_conf_places(log, alt, 200.27), trial


def test_answer_confidence_matches_f2_combine():
    from low_alt import confidence as CONF
    sg = 15.0
    D = [[0.0, 0.0, -12.0]]                                                    # one strong D place
    assert F2.answer_confidence((0.0, 0.0), D, None, sg) == CONF.confidence((0.0, 0.0), [(0.0, 0.0, -12.0)], 2 * sg)
    assert F2.answer_confidence((0.0, 0.0), D, None, sg) > 0.999
    b = dict(status="no_match", est_e=1000.0, est_n=0.0, sig_blocks=9.0, thr=2.0)   # B checked a far place (refused): still a competitor
    want = CONF.confidence((0.0, 0.0), [(0.0, 0.0, -12.0), (1000.0, 0.0, CONF.log10_nfa_b(9.0, 2.0))], 2 * sg)
    assert F2.answer_confidence((0.0, 0.0), D, b, sg) == want and want < F2.answer_confidence((0.0, 0.0), D, None, sg)
    assert F2.answer_confidence((0.0, 0.0), D, dict(status="no_match", reason="no candidate"), sg) == F2.answer_confidence((0.0, 0.0), D, None, sg)
    only_b = F2.answer_confidence((1000.0, 0.0), None, dict(b, status="ok"), sg)  # B alone: its block evidence vs "none of them"
    assert abs(only_b - 1.0 / (1.0 + 10 ** CONF.log10_nfa_b(9.0, 2.0))) < 1e-12
    assert F2.answer_confidence((500.0, 0.0), D, None, sg) == 0.0              # answer at no verified place
