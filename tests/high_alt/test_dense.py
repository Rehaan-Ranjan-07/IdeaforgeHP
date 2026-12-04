"""Whole-picture search turn/scale tries (ppt/matching/dense.py): the coarse-to-fine walk finds the same best try as the full
grid with fewer tries, and the default grid is unchanged.

Ported to high_alt 7.0.0: imports only (ppt.matching.dense -> high_alt.runner.matching.dense, ppt.search.area -> high_alt.runner.area).
"""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from high_alt.runner.matching.dense import _c2f_order, match_dense  # noqa: E402


def test_c2f_walk_finds_peak_of_smooth_surface():
    rots = list(np.arange(-12, 12.01, 1.5))
    scs = list(np.round(np.arange(0.86, 1.181, 0.04), 2))
    for r_true, s_true in ((-10.5, 1.14), (0.0, 1.02), (7.5, 0.86), (12.0, 1.18)):
        seen = []

        def surface(i, j):
            return -((rots[i] - r_true) / 3.0) ** 2 - ((scs[j] - s_true) / 0.08) ** 2

        def score(i, j):
            seen.append((i, j))
            return surface(i, j)

        _c2f_order(rots, scs, score)
        best = max(seen, key=lambda c: surface(*c))
        assert (rots[best[0]], scs[best[1]]) == (r_true, s_true)
        assert len(set(seen)) < 0.5 * len(rots) * len(scs)


def _texture(n=360, seed=3):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 2.5)
    return (img - img.min()) / (img.max() - img.min()) * 1000 + 100


def test_match_dense_c2f_same_answer_as_grid():
    ref = _texture()
    rmask = np.ones(ref.shape, bool)
    # photo = a patch of the map turned by 7.5 deg and shrunk 4% about its centre pixel
    c = (180.0, 180.0)
    A = cv2.getRotationMatrix2D(c, -7.5, 1 / 0.96)
    turned = cv2.warpAffine(ref, A, ref.shape[::-1], flags=cv2.INTER_LINEAR)
    q = turned[120:240, 110:250].copy()
    qmask = np.ones(q.shape, bool)
    uav = (c[0] - 110, c[1] - 120)
    rots = tuple(np.arange(-12, 12.01, 1.5))
    scs = (0.88, 0.92, 0.96, 1.0, 1.04, 1.08)
    g = match_dense(q, qmask, ref, rmask, uav, rots, scs, search="grid")
    f = match_dense(q, qmask, ref, rmask, uav, rots, scs, search="c2f")
    assert (g["rot"], g["scale"]) == (f["rot"], f["scale"]) == (7.5, 0.96)
    assert np.allclose(g["uav_ref_px"], f["uav_ref_px"])
    assert np.hypot(*(g["uav_ref_px"] - np.array(c))) < 1.0
    assert len(f["tries"]) < 0.5 * len(g["tries"]) and len(g["tries"]) == len(rots) * len(scs)
    with pytest.raises(ValueError):
        match_dense(q, qmask, ref, rmask, uav, rots, scs, search="bogus")


# ----------------------------------------------------------------------------- CFOG edge kernel (sobel3 default)
@pytest.fixture
def edge_reset():
    from high_alt.runner.matching import dense
    dense.reset_edge()
    yield dense
    dense.reset_edge()


def _edge_texture(seed=0, n=96):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.uniform(0, 255, (n, n)).astype(np.float32), (0, 0), 2.0)


def _cfog_original(img, mask, n_orient=9, sigma_grad=1.0, sigma_space=2.5):
    """The RAW CFOG code (Sobel 3x3), as in the first commit: reference for ksize=3."""
    a = img.astype(np.float32)
    lo, hi = np.percentile(a[mask], [1, 99])
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    a = np.where(mask, a, float(np.median(a[mask]))).astype(np.float32)
    a = cv2.GaussianBlur(a, (0, 0), sigma_grad)
    gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    th = np.arange(n_orient) * np.pi / n_orient
    ch = np.stack([np.abs(gx * np.cos(t) + gy * np.sin(t)) for t in th], -1)
    for k in range(n_orient):
        ch[..., k] = cv2.GaussianBlur(ch[..., k], (0, 0), sigma_space)
    ch = 0.25 * np.roll(ch, 1, -1) + 0.5 * ch + 0.25 * np.roll(ch, -1, -1)
    ch /= np.linalg.norm(ch, axis=-1, keepdims=True) + 1e-6
    ch[~mask] = 0
    return ch


def test_default_kernel_is_sobel3(edge_reset):
    dense = edge_reset
    assert dense.EDGE == {"ksize": 3} and dense.edge_tag() == "sobel3"


def test_ksize3_is_the_raw_cfog(edge_reset):
    dense = edge_reset
    img = _edge_texture(1)
    mask = np.ones(img.shape, bool)
    mask[:, :10] = False
    dense.set_edge(ksize=3)
    assert dense.edge_tag() == "sobel3"
    assert np.array_equal(dense.cfog(img, mask), _cfog_original(img, mask))


def test_sobel5_differs_and_stays_normalised(edge_reset):
    dense = edge_reset
    img = _edge_texture(3)
    dense.set_edge(ksize=5)
    f5 = dense.cfog(img)
    dense.set_edge(ksize=3)
    f3 = dense.cfog(img)
    assert f5.shape == f3.shape and np.allclose(np.linalg.norm(f5, axis=-1), 1, atol=1e-4)
    assert not np.allclose(f5, f3, atol=1e-4)
    for bad in (4, 7, 0):
        with pytest.raises(ValueError):
            dense.set_edge(ksize=bad)


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not _cuda(), reason="needs CUDA")
@pytest.mark.parametrize("ksize", [3, 5])
def test_cfog_torch_matches_cpu(edge_reset, ksize):
    from high_alt.runner.area import cfog_torch
    dense = edge_reset
    dense.set_edge(ksize=ksize)
    img = _edge_texture(4, 128)
    mask = np.ones(img.shape, bool)
    mask[:20, :] = False
    assert np.abs(dense.cfog(img, mask) - cfog_torch(img, mask)).max() < 1e-4
