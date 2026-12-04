"""madcow_np (NumPy MaDCoW, no torch) against madcow.py (torch): FMA emulation, L-BFGS port, analytic gradients vs
autograd, and the full warp on synthetic frames with straight roads and margin objects.

Version 7.1.0 (2026-12-04). Needs torch (the reference); skipped without it.
"""
from fractions import Fraction

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from high_alt.image_proc.tirpp import madcow as mt                    # noqa: E402  torch reference
from high_alt.image_proc.tirpp import madcow_np as mn                 # noqa: E402
from high_alt.image_proc.tirpp.enhance import robust_normalize      # noqa: E402
from high_alt.image_proc.tirpp.geometry import Camera               # noqa: E402
from high_alt.image_proc.tirpp.lbfgs_np import fma, lbfgs           # noqa: E402

META = dict(cam_fx=202.4, cam_fy=202.3, cam_cx=163.5, cam_cy=121.7, cam_k1=-0.2776, cam_k2=0.0649, cam_k3=0.0,
            cam_p1=0.00086, cam_p2=-0.00014)


def scene(seed, W=320, H=256, meta=META):
    """Rectilinear scene (straight roads, compact hot objects near the margins) seen through the lens."""
    rng = np.random.default_rng(seed)
    cam = Camera.from_metadata_row(meta)
    K, D = cam.K, cam.D
    Wc, Hc = 2 * W, 2 * H
    Kc = K.copy(); Kc[0, 2] = Wc / 2; Kc[1, 2] = Hc / 2
    yy, xx = np.mgrid[0:Hc, 0:Wc]
    img = (20700 + 120 * np.sin(xx / (25 + 10 * rng.random())) * np.cos(yy / (31 + 10 * rng.random()))).astype(np.float32)
    for _ in range(rng.integers(3, 6)):
        p = rng.random(2) * [Wc, Hc]; ang = rng.random() * np.pi
        d = np.array([np.cos(ang), np.sin(ang)]) * 2000
        cv2.line(img, tuple(int(v) for v in p - d), tuple(int(v) for v in p + d), float(20700 + rng.choice([-400, 450])),
                 int(rng.integers(3, 8)))
    for _ in range(rng.integers(4, 9)):
        r = (0.55 + 0.4 * rng.random()) * min(Wc, Hc) / 2; a = rng.random() * 2 * np.pi
        c = (int(Wc / 2 + r * np.cos(a) * Wc / Hc), int(Hc / 2 + r * np.sin(a)))
        cv2.rectangle(img, (c[0] - 9, c[1] - 7), (c[0] + 9, c[1] + 7), float(20700 + 900 + 300 * rng.random()), -1)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    u = cv2.undistortPoints(np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2), K, D, P=Kc).reshape(H, W, 2)
    raw = cv2.remap(img, u[..., 0].astype(np.float32), u[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101)
    raw = np.clip(raw + rng.normal(0, 15, raw.shape), 0, 65535).astype(np.uint16)
    xn, _, _ = robust_normalize(raw.astype(np.float32), None, 0.1, 99.9)
    return xn


# ---------------------------------------------------------------------------------------------- fma
def _exact_fma(a, b, c):
    return np.array([float(Fraction(x) * Fraction(y) + Fraction(z)) for x, y, z in zip(a, b, c)])


def test_fma_matches_exact_rounding():
    rng = np.random.default_rng(0)
    n = 20000
    a = rng.normal(size=n) * 10.0 ** rng.integers(-8, 8, n)
    b = rng.normal(size=n) * 10.0 ** rng.integers(-8, 8, n)
    c = rng.normal(size=n) * 10.0 ** rng.integers(-8, 8, n)
    # hard cases: c cancels a*b almost exactly; a*b + c lands on a rounding tie of the two-rounding result
    c[:2000] = -(a[:2000] * b[:2000])
    c[2000:4000] = -(a[2000:4000] * b[2000:4000]) * (1 + 2.0 ** -40)
    a[4000:6000] = 1 + 2.0 ** -30 * rng.integers(1, 2 ** 20, 2000); b[4000:6000] = 1 + 2.0 ** -30 * rng.integers(1, 2 ** 20, 2000)
    c[4000:6000] = -1.0
    got = fma(a, b, c)
    assert np.array_equal(got, _exact_fma(a, b, c))


def test_fma_is_torch_add_alpha():
    """torch's p.add_(d, alpha=t) (what L-BFGS uses) == fma(d, t, p), bit for bit."""
    rng = np.random.default_rng(1)
    p, d = rng.normal(size=4003), rng.normal(size=4003) * 1e-3
    for t in (0.37311, -1.7e-3, 3.0):
        ref = torch.tensor(p).add_(torch.tensor(d), alpha=t).numpy()
        assert np.array_equal(fma(d, t, p), ref)


# ---------------------------------------------------------------------------------------------- L-BFGS port
def _rosen(x):
    f = ((1 - x[:-1]) ** 2).sum() + 100 * ((x[1:] - x[:-1] ** 2) ** 2).sum()
    g = np.zeros_like(x)
    g[:-1] += -2 * (1 - x[:-1]) - 400 * x[:-1] * (x[1:] - x[:-1] ** 2)
    g[1:] += 200 * (x[1:] - x[:-1] ** 2)
    return f, g


@pytest.mark.parametrize("max_iter,atol", [(5, 1e-12), (20, 1e-9), (60, 1e-6)])
def test_lbfgs_follows_torch(max_iter, atol):
    """Same branches (same evaluation count); iterates agree up to growth of 1-ulp dot differences (torch: MKL or
    OpenBLAS ddot, numpy: its own OpenBLAS), which Rosenbrock's conditioning amplifies over many iterations."""
    x0 = np.linspace(-1.2, 1.0, 12)
    p = torch.tensor(x0, requires_grad=True)
    opt = torch.optim.LBFGS([p], lr=1, max_iter=max_iter, line_search_fn="strong_wolfe")
    n = {"e": 0}

    def closure():
        opt.zero_grad()
        f, g = _rosen(p.detach().numpy())
        n["e"] += 1
        p.grad = torch.tensor(g)
        return torch.tensor(f)
    opt.step(closure)
    x, nev = lbfgs(_rosen, x0, lr=1, max_iter=max_iter)
    assert nev == n["e"]                                                 # same decisions, same number of evaluations
    np.testing.assert_allclose(x, p.detach().numpy(), rtol=0, atol=atol)


# ---------------------------------------------------------------------------------------------- gradients
@pytest.fixture(scope="module")
def frame_problem():
    W = mn.MaDCoWWarper(Camera.from_metadata_row(META), mode="rect")
    img = scene(0)
    lines, roi_v, wv, _, _ = W._content(img)
    assert lines and roi_v, "the synthetic frame must exercise the line and ROI terms"
    w = wv.astype(np.float64); cosphi = np.cos(W.V_phi)
    Ts = [W._roi_projection(inr, w, cosphi, W.V_sg) for inr in roi_v]
    return W, lines, roi_v, Ts, wv, w, cosphi


def _torch_main_energy(W, lines, roi_v, Ts, wv):
    """madcow.py prepare()'s energy(), verbatim, as a function of (P, sides)."""
    w_t = torch.tensor(wv, dtype=torch.float64)
    cos_t = torch.tensor(np.cos(W.V_phi), dtype=torch.float64)
    sg_t = torch.tensor(W.V_sg, dtype=torch.float64)
    L_idx, L_w = [], []
    for a, b, _ in lines:
        om = np.arccos(np.clip(a @ b, -1, 1))
        pts = np.stack([(np.sin((1 - t) * om) * a + np.sin(t * om) * b) / max(np.sin(om), 1e-9) for t in np.linspace(0, 1, 12)])
        i, w_ = W._bilinear(*mn._lp_from_dirs(pts)); L_idx.append(i); L_w.append(w_)
    L_idx_t = torch.tensor(np.stack(L_idx)); L_w_t = torch.tensor(np.stack(L_w))
    R_t = {s: tuple(torch.tensor(a) for a in W._bilinear(*W.border_lp[s])) for s in W.border_lp}
    anc = torch.tensor(W.anchor); sg_anc = sg_t[anc]
    roi_t = [(torch.tensor(inr), torch.tensor(T[inr])) for T, inr in zip(Ts, roi_v)]
    pr = W.p
    R90 = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64)
    scale = 1.0 / W.step ** 2

    def energy(P, sides):
        flat = P.reshape(-1, 2)
        e = pr["w_conf"] * mt.MaDCoWWarper._conformal(P, w_t, cos_t) + pr["w_smooth"] * mt.MaDCoWWarper._smooth(P, w_t, cos_t)
        for inr_t, T_t in roi_t:
            e = e + pr["w_dvc"] * ((P[inr_t] - T_t) ** 2).sum()
        q = (flat[L_idx_t] * L_w_t[..., None]).sum(-2)
        dvec = q[:, -1] - q[:, 0]
        n = dvec / dvec.norm(dim=-1, keepdim=True).clamp_min(1e-9) @ R90.T
        e = e + pr["w_line"] * ((((q - q[:, :1]) * n[:, None]).sum(-1)) ** 2).sum()
        e = e + pr["w_anchor"] * ((P[anc] - sg_anc) ** 2).sum()
        for side, (i, w_) in R_t.items():
            q = (flat[i] * w_[..., None]).sum(-2)
            k, c = {"left": (0, 0), "right": (1, 0), "top": (2, 1), "bottom": (3, 1)}[side]
            e = e + pr["w_rect"] * ((q[:, c] - sides[k]) ** 2).sum()
        return e * scale
    return energy


def test_main_energy_and_gradient_match_autograd(frame_problem):
    W, lines, roi_v, Ts, wv, w, cosphi = frame_problem
    fg, x0, nP = W._main_problem(lines, roi_v, Ts, w, cosphi)
    energy = _torch_main_energy(W, lines, roi_v, Ts, wv)
    rng = np.random.default_rng(3)
    for amp in (0.0, 1e-3, 3e-2):                                         # at the start point and away from it
        x = x0 + amp * rng.normal(size=x0.shape)
        P = torch.tensor(x[:nP].reshape(W.V_sg.shape), requires_grad=True)
        s = torch.tensor(x[nP:], requires_grad=True)
        e_t = energy(P, s); e_t.backward()
        g_t = np.concatenate([P.grad.numpy().ravel(), s.grad.numpy()])
        e_n, g_n = fg(x)
        assert e_n == pytest.approx(float(e_t), rel=1e-13)
        assert np.abs(g_n - g_t).max() <= 1e-12 * np.abs(g_t).max()


def test_roi_energy_and_gradient_match_autograd(frame_problem):
    W, lines, roi_v, Ts, wv, w, cosphi = frame_problem
    Wt = mt.MaDCoWWarper.__new__(mt.MaDCoWWarper)                    # reuse madcow.py's T_of / _conformal
    w_t = torch.tensor(wv, dtype=torch.float64); cos_t = torch.tensor(cosphi); sg_t = torch.tensor(W.V_sg)
    Vd = torch.tensor(W.V_dir, dtype=torch.float64)
    rng = np.random.default_rng(4)
    for inr in roi_v:
        fg, prm0, _ = W._roi_problem(inr, w, cosphi, W.V_sg)
        inr_t = torch.tensor(inr)
        a0 = inr[:-1, :-1].astype(int) + inr[:-1, 1:].astype(int) + inr[1:, :-1].astype(int)
        bq = torch.tensor((a0 > 0) & (a0 < 3))
        for amp in (0.0, 1e-2):
            prm_np = prm0 + amp * rng.normal(size=6)
            prm = torch.tensor(prm_np, requires_grad=True)
            lam, phi, a, b, tx, ty = prm                                  # madcow.py _roi_projection.T_of, verbatim
            z = torch.stack([torch.cos(phi) * torch.sin(lam), torch.sin(phi), torch.cos(phi) * torch.cos(lam)])
            x = torch.stack([torch.cos(lam), torch.zeros((), dtype=torch.float64), -torch.sin(lam)])
            y = torch.cross(z, x, dim=0)
            pz = (Vd * z).sum(-1).clamp_min(1e-3)
            px = (Vd * x).sum(-1) / pz; py = (Vd * y).sum(-1) / pz
            T = torch.stack([a * px + b * py + tx, -b * px + a * py + ty], -1)
            e_t = Wt._conformal(torch.where(inr_t[..., None], T, sg_t), w_t, cos_t, rows=bq)
            e_t.backward()
            e_n, g_n = fg(prm_np)
            assert e_n == pytest.approx(float(e_t), rel=1e-13)
            np.testing.assert_allclose(g_n, prm.grad.numpy(), rtol=1e-10, atol=1e-12 * np.abs(prm.grad.numpy()).max())


# ---------------------------------------------------------------------------------------------- end to end
def _map_dev(a, b):
    m = a.mask & b.mask
    return max(np.abs(a.map_x - b.map_x)[m].max(), np.abs(a.map_y - b.map_y)[m].max()), int((a.mask != b.mask).sum())


@pytest.mark.parametrize("seed", range(6))
def test_warp_matches_torch_to_its_own_reproducibility(seed):
    """The warp's L-BFGS stops at 80 iterations, before convergence, so its end point depends on the path, and a
    1-ulp change anywhere moves it. The bar is therefore torch's OWN reproducibility on this frame: how far the torch
    warp moves when its stereographic start / anchor target changes by 1 ulp (max over three such changes). On frames
    where the solve settles this is ~3e-5 px; on the others a few hundredths of a pixel."""
    torch.set_num_threads(1)
    img = scene(seed)
    cam = Camera.from_metadata_row(META)
    ref = mt.MaDCoWWarper(cam, mode="rect").prepare(img)
    floor_px, floor_mask = 0.0, 0
    for direction, which in ((np.inf, slice(None)), (-np.inf, slice(None)), (np.inf, (slice(None), slice(None), 0))):
        w = mt.MaDCoWWarper(cam, mode="rect")
        sg = w.V_sg.copy(); sg[which] = np.nextafter(sg[which], direction); w.V_sg = sg
        dpx, dm = _map_dev(w.prepare(img), ref)
        floor_px, floor_mask = max(floor_px, dpx), max(floor_mask, dm)
    got = mn.MaDCoWWarper(cam, mode="rect").prepare(img)
    assert got.map_x.shape == ref.map_x.shape
    dpx, dm = _map_dev(got, ref)
    assert dpx <= max(3 * floor_px, 1e-4), (dpx, floor_px)
    assert dm <= max(3 * floor_mask, 1e-4 * ref.mask.size), (dm, floor_mask)
    assert got.log["madcow_E1"] == pytest.approx(ref.log["madcow_E1"], rel=5e-3)     # same quality of optimum


# ---------------------------------------------------------------------------------------------- bit-identical parts
def test_project_matches_cv2_projectpoints():
    W = mn.MaDCoWWarper(Camera.from_metadata_row(META))
    rng = np.random.default_rng(5)
    x, y = rng.uniform(-1.2, 1.2, 200000), rng.uniform(-1.0, 1.0, 200000)
    ref, _ = cv2.projectPoints(np.stack([x, y, np.ones_like(x)], 1), np.zeros(3), np.zeros(3), W.K, W.D)
    px, py = W._project(x, y)
    # bit-identical where OpenCV is compiled without FMA contraction (x86); else equal once stored as float32 maps
    assert np.array_equal(px.astype(np.float32), ref[:, 0, 0].astype(np.float32))
    assert np.array_equal(py.astype(np.float32), ref[:, 0, 1].astype(np.float32))


@pytest.mark.parametrize("seed", range(3))
def test_build_maps_identical_to_torch_version(seed):
    """Vectorised triangle tables + NumPy projectPoints: same maps and mask as madcow.py from the same mesh."""
    cam = Camera.from_metadata_row(META)
    Wn = mn.MaDCoWWarper(cam).prepare(scene(seed))
    Wt = mt.MaDCoWWarper(cam)
    Wt._P, Wt._sides = Wn._P.copy(), Wn._sides.copy()
    Wt._build_maps()
    assert np.array_equal(Wn.map_x, Wt.map_x) and np.array_equal(Wn.map_y, Wt.map_y) and np.array_equal(Wn.mask, Wt.mask)


def test_roi_box_crop_is_bit_identical(frame_problem):
    """The ROI energy on the bounding box == the same energy on the full mesh, bit for bit."""
    W, lines, roi_v, Ts, wv, w, cosphi = frame_problem
    rng = np.random.default_rng(6)
    for inr in roi_v:
        fg, prm0, T_of = W._roi_problem(inr, w, cosphi, W.V_sg)
        a0 = inr[:-1, :-1].astype(int) + inr[:-1, 1:].astype(int) + inr[1:, :-1].astype(int)
        bq = (a0 > 0) & (a0 < 3)
        for amp in (0.0, 1e-2):
            prm = prm0 + amp * rng.normal(size=6)
            P = W.V_sg.copy(); P[inr] = T_of(prm, W.V_dir[inr])
            e_full, _ = mn._conformal_eg(P, w, cosphi, rows=bq)
            assert fg(prm)[0] == e_full


# ---------------------------------------------------------------------------------------------- torch-exact mode
# Bit-for-bit replication of torch's arithmetic. The kernels that differ between torch builds (dot = linked BLAS;
# 0-d cos/sin/sqrt = SLEEF / MKL VML on x86, libm on the Jetson) are taken from the running torch here, so this checks
# everything else on any machine: cascade sums, autograd formulas and accumulation order, L-BFGS 0-d tensor
# semantics. The Jetson-specific kernels are probed by container_jetson/tests/jetson/probe_torch_kernels.py.
from high_alt.image_proc.tirpp.torch_numerics import (SumPlan, TorchNumerics, tsum, tsum_inner,  # noqa: E402
                                                     tsum_outer, tsum_strided)


def _lanes():
    return {"AVX2": 4, "AVX512": 8}.get(torch.backends.cpu.get_cpu_capability(), 2)


def _torch_numerics():
    t64 = lambda v: torch.tensor(float(v), dtype=torch.float64)                 # noqa: E731
    return TorchNumerics(
        lanes=_lanes(),
        dot=lambda a, b: torch.tensor(a).dot(torch.tensor(b)).item(),
        axpy=lambda p, d, t: torch.tensor(p).add_(torch.tensor(d), alpha=float(t)).numpy(),
        cos=lambda v: torch.cos(t64(v)).item(), sin=lambda v: torch.sin(t64(v)).item(),
        sqrt=lambda v: torch.sqrt(t64(v)).item())


def test_cascade_sums_match_torch():
    torch.set_num_threads(1)
    V, rng = _lanes(), np.random.default_rng(0)
    for n in list(range(0, 80)) + [511, 512, 513, 1938, 2028, 4060, 5000, 20000]:
        x = rng.normal(size=n) * 10.0 ** rng.uniform(-3, 3, n)
        assert torch.tensor(x).sum().item() == tsum(x, V), n
    for shape, axis in [((40, 12, 2), 1), ((2028, 3), 0), ((300, 3), 1), ((300, 48), 1), ((500, 17), 0)]:
        X = rng.normal(size=shape) * 10.0 ** rng.uniform(-3, 3, shape)
        mine = tsum_inner(X, V) if axis == X.ndim - 1 else tsum_outer(X, V)
        assert np.array_equal(torch.tensor(X).sum(axis).numpy(), mine), shape
    X = rng.normal(size=(39, 52, 2))
    assert torch.tensor(X)[..., 0].sum().item() == tsum_strided(X[..., 0])


def test_sum_plan_equals_dense_cascade():
    rng = np.random.default_rng(1)
    for n in (1, 7, 257, 2028):
        for V in (2, 4):
            for kind in ("contiguous", "rowsum"):
                S = np.sort(rng.choice(n, size=min(n, 40), replace=False))
                x = np.zeros(n); x[S] = rng.normal(size=len(S)) * 10.0 ** rng.uniform(-3, 3, len(S))
                ref = tsum(x, V) if kind == "contiguous" else tsum_strided(x)
                assert SumPlan(n, S, kind, V)(x[S].tolist()) == ref


def test_main_energy_exact_matches_autograd_bitwise(frame_problem):
    W, lines, roi_v, Ts, wv, w, cosphi = frame_problem
    fg, x0, nP = W._main_problem_exact(lines, roi_v, Ts, w, cosphi, _torch_numerics())
    energy = _torch_main_energy(W, lines, roi_v, Ts, wv)
    rng = np.random.default_rng(3)
    for amp in (0.0, 1e-3, 3e-2):
        x = x0 + amp * rng.normal(size=x0.shape)
        P = torch.tensor(x[:nP].reshape(W.V_sg.shape), requires_grad=True)
        s = torch.tensor(x[nP:], requires_grad=True)
        e = energy(P, s); e.backward()
        en, gn = fg(x)
        assert en == e.item()
        assert np.array_equal(gn, np.concatenate([P.grad.numpy().ravel(), s.grad.numpy()]))


def test_roi_exact_fast_equals_dense(frame_problem):
    W, lines, roi_v, Ts, wv, w, cosphi = frame_problem
    nm = _torch_numerics()
    for inr in roi_v:
        fd, p0, Td = W._roi_problem_exact_dense(inr, w, cosphi, W.V_sg, nm)
        ff, _, Tf = W._roi_problem_exact(inr, w, cosphi, W.V_sg, nm)
        for amp in (0.0, 1e-2):
            p = p0 + amp * np.random.default_rng(0).normal(size=6)
            ed, gd = fd(p); ef, gf = ff(p)
            assert ed == ef and np.array_equal(gd, gf)
        assert np.array_equal(Td(p0, W.V_dir), Tf(p0, W.V_dir))


@pytest.mark.parametrize("seed", [0, 3, 6, 9])
def test_exact_warp_bit_identical_to_torch(seed):
    torch.set_num_threads(1)
    img = scene(seed)
    cam = Camera.from_metadata_row(META)
    ref = mt.MaDCoWWarper(cam, mode="rect").prepare(img)
    got = mn.MaDCoWWarper(cam, mode="rect", numerics=_torch_numerics()).prepare(img)
    for k in ("_P", "map_x", "map_y", "mask"):
        assert np.array_equal(getattr(got, k), getattr(ref, k)), k


# ---------------------------------------------------------------------------------------------- low_alt copies
LOW_ALT_REWRITES = [
    ("from high_alt.image_proc.cv_compat import remap\n",
     "from cv2 import remap                                  # low_alt: OpenCV 4.10 remap, as the vendored tirpp/madcow.py\n"),
    ("from high_alt.image_proc.tirpp.geometry import Camera, Undistorter\n",
     "from tirpp.geometry import Camera, Undistorter         # vendored newprep/tirpp (on sys.path via prep_v2._tirpp)\n"),
    ("from high_alt.image_proc.tirpp.lbfgs_np import ", "from .lbfgs_np import "),
    ("from high_alt.image_proc.tirpp.torch_numerics import ", "from .torch_numerics import "),
]


@pytest.mark.parametrize("name", ["madcow_np.py", "lbfgs_np.py", "torch_numerics.py"])
def test_low_alt_copies_in_sync(name):
    """low_alt/<name> = header line + high_alt/image_proc/tirpp/<name> with LOW_ALT_REWRITES applied, nothing else."""
    from pathlib import Path
    code = Path(__file__).resolve().parents[2] / "code"
    src = (code / "high_alt" / "image_proc" / "tirpp" / name).read_text()
    for a, b in LOW_ALT_REWRITES:
        src = src.replace(a, b)
    low = (code / "low_alt" / name).read_text()
    header, body = low.split("\n", 1)
    assert header.startswith("# low_alt ") and body == src
