"""MaDCoW's numpy solver (third_party/newprep/tirpp/madcow.py, solver="numpy"): the gradients written out by hand against finite differences, the
L-BFGS port on problems with a known minimum, and a whole prepare() without torch. The comparison with the original torch solver needs torch and is
marked `gpu` (not in CI); in the image, which has no pytest:  python3 tests/golden_test_madcow_solver.py

Named golden_test_*.py so that `python -m unittest discover tests` (stdlib only) does not import it.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    import pytest
except ImportError:                                   # the serving image: run as a script
    pytest = None

NEWPREP = Path(__file__).resolve().parent.parent / "code" / "third_party" / "newprep"
if str(NEWPREP) not in sys.path:
    sys.path.append(str(NEWPREP))
from tirpp import madcow as M  # noqa: E402
from tirpp.geometry import Camera  # noqa: E402


def _fd(f, x, h=1e-6):
    g = np.zeros(x.size)
    for i in range(x.size):
        a, b = x.copy().ravel(), x.copy().ravel()
        a[i] += h; b[i] -= h
        g[i] = (f(a.reshape(x.shape)) - f(b.reshape(x.shape))) / (2 * h)
    return g.reshape(x.shape)


def _frame():
    rng = np.random.default_rng(3)
    x = cv2.GaussianBlur(rng.random((256, 320)).astype(np.float32), (0, 0), 3.0)
    x = (x - x.min()) / (x.max() - x.min()) * 0.5 + 0.2
    cv2.line(x, (30, 40), (290, 70), 0.95, 3); cv2.line(x, (60, 230), (300, 150), 0.05, 3)
    cv2.circle(x, (275, 205), 12, 1.0, -1); cv2.rectangle(x, (20, 20), (45, 50), 0.0, -1)
    return x


def test_energy_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    P, w, c = rng.normal(size=(7, 9, 2)), rng.random((7, 9)) + 0.2, np.cos(rng.uniform(-0.6, 0.6, (7, 9)))
    rows = rng.random((6, 8)) > 0.5
    for fn in (lambda p: M._conformal_np(p, w, c), lambda p: M._conformal_np(p, w, c, rows=rows), lambda p: M._smooth_np(p, w, c)):
        assert np.allclose(fn(P)[1], _fd(lambda p: fn(p)[0], P), rtol=1e-6, atol=1e-7)


def test_roi_projection_gradient_matches_finite_differences():
    W = M.MaDCoWWarper(Camera(), mode="rect")
    rng = np.random.default_rng(1)
    prm = np.array([0.2, -0.15, 1.05, 0.03, 0.1, -0.05])
    gT = rng.normal(size=W.V_dir.shape[:2] + (2,))
    g = W._roi_T_np(prm, gT)[1]
    assert np.allclose(g, _fd(lambda p: float((W._roi_T_np(p) * gT).sum()), prm), rtol=1e-6, atol=1e-6)


def test_lbfgs_reaches_a_known_minimum():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(30, 12)); b = rng.normal(size=30)
    x = M._lbfgs_np(lambda v: (float(((A @ v - b) ** 2).sum()), 2 * A.T @ (A @ v - b)), np.zeros(12), 200)
    assert np.allclose(x, np.linalg.lstsq(A, b, rcond=None)[0], atol=1e-3)      # stops, as torch does, once the energy changes by < 1e-9
    rosen = lambda v: (float(100 * (v[1] - v[0] ** 2) ** 2 + (1 - v[0]) ** 2),                      # noqa: E731
                       np.array([-400 * v[0] * (v[1] - v[0] ** 2) - 2 * (1 - v[0]), 200 * (v[1] - v[0] ** 2)]))
    assert np.allclose(M._lbfgs_np(rosen, np.array([-1.2, 1.0]), 500), [1.0, 1.0], atol=1e-3)
    start = np.array([3.0, -2.0])                                                                 # already at a minimum: returned as it is
    assert np.array_equal(M._lbfgs_np(lambda v: (0.0, np.zeros(2)), start, 10), start)


def test_prepare_runs_without_torch_and_is_repeatable():
    had_torch = "torch" in sys.modules
    x = _frame()
    a = M.MaDCoWWarper(Camera(), mode="rect").prepare(x)
    b = M.MaDCoWWarper(Camera(), mode="rect").prepare(x)
    assert had_torch or "torch" not in sys.modules                 # the numpy solver never imports torch
    assert a.solver == "numpy" and np.array_equal(a._P, b._P) and np.array_equal(a.map_x, b.map_x)
    assert np.isfinite(a._P).all() and a.log["madcow_E1"] <= a.log["madcow_E0"] and a.mask.any()
    out = a.undistort(x)
    assert out.shape == a.mask.shape and bool(np.isfinite(out).all())
    try:
        M.MaDCoWWarper(Camera(), solver="scipy")
        raise AssertionError("an unknown solver must be refused")
    except ValueError:
        pass


def test_the_numpy_solver_and_the_torch_solver_agree():
    """The per-ROI solves agree closely; run to convergence, both solvers reach the same warp (at the normal 80 iterations the solve is cut
    short and small rounding differences grow, so the two are compared at convergence)."""
    if pytest is not None:
        pytest.importorskip("torch")
    x = _frame()
    t, n = (M.MaDCoWWarper(Camera(), mode="rect", solver=s, iters=4000).prepare(x) for s in ("torch", "numpy"))
    assert len(t.roi_vertices) == len(n.roi_vertices)
    assert abs(t.log["madcow_E1"] - n.log["madcow_E1"]) <= 1e-5 * abs(t.log["madcow_E1"])
    assert float(np.abs(t._P - n._P).max()) * t.f < 0.05           # output pixels


if pytest is not None:
    test_the_numpy_solver_and_the_torch_solver_agree = pytest.mark.gpu(test_the_numpy_solver_and_the_torch_solver_agree)

if __name__ == "__main__":
    for _n, _f in sorted(globals().items()):
        if _n.startswith("test_"):
            _f(); print("ok", _n)
