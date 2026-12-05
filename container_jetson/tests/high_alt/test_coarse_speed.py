"""FAST coarse_* flags (default off): each path gives the same coarse answer as the path it replaces.

Run on CPU torch (PPT_DEVICE=cpu) so no GPU is needed; the same code runs on CUDA."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from high_alt.common import fast
from high_alt.runner import area


@pytest.fixture(autouse=True)
def _flags_reset():
    saved = dict(fast.ON)
    yield
    fast.ON.clear()
    fast.ON.update(saved)


def test_new_flags_are_opt_in_not_in_all_or_exact():
    for f in ("coarse_keep_cache", "coarse_batch_rot", "coarse_gpu_templates", "coarse_cpu_overlap"):
        assert f in fast.FLAGS and f in fast.OPT_IN
        assert not fast.parse("all")[f] and not fast.parse("exact")[f]
        assert fast.parse(f"all,{f}")[f]


def _templates(rng, H, W, bands=2, rots=4, C=9, border=True):
    """Random templates in templates_gpu's tuple layout: per band one shape, drone pixels that cross the border."""
    out = []
    for b in range(bands):
        h, w = 40 + 6 * b, 52 + 4 * b
        for r in range(rots):
            Q = torch.from_numpy(rng.standard_normal((h, w, C)).astype(np.float32))
            M = torch.from_numpy((rng.random((h, w)) > 0.1).astype(np.float32))
            Qz = (Q - (Q * M[..., None]).sum((0, 1)) / M.sum()) * M[..., None]
            ux = int(rng.integers(-5, w)) if border else w // 2
            uy = int(rng.integers(-5, h)) if border else h // 2
            out.append((Qz, M, (float(r), float(b)), (ux, uy), b, float(M.sum()), float((Qz.double() ** 2).sum())))
    return out


@pytest.mark.parametrize("batch_mb", [1, 64, 4096])
def test_score_map_gpu_b_matches_score_map_gpu_t(batch_mb):
    rng = np.random.default_rng(0)
    H, W = 150, 170
    R = rng.standard_normal((H, W, 9)).astype(np.float32)
    rm = np.ones((H, W), bool)
    rm[:, :6] = False                                       # masked map border
    tm = _templates(rng, H, W)
    bits = rng.integers(0, 4, (H, W)).astype(np.int32)      # which band may score where
    bits[:10] = 0
    s_old, t_old = area.score_map_gpu_t(area.ref_spectra_gpu(R, rm), tm, band_bits=bits)
    s_new, t_new = area.score_map_gpu_b(area.ref_spectra_gpu(R, rm), tm, band_bits=bits, batch_mb=batch_mb)
    assert torch.allclose(s_old, s_new, atol=1e-5), float((s_old - s_new).abs().max())
    differ = t_old != t_new
    # a tag may only differ where two templates tie within float noise
    assert float(differ.float().mean()) < 1e-3, float(differ.float().mean())
    assert (s_old > -1).any()


def test_score_map_gpu_b_without_band_bits_and_skipped_templates():
    rng = np.random.default_rng(1)
    H, W = 90, 100
    R = rng.standard_normal((H, W, 9)).astype(np.float32)
    rm = np.ones((H, W), bool)
    tm = _templates(rng, H, W, bands=1, rots=3)
    tiny = torch.zeros((10, 10, 9)), torch.zeros((10, 10)), (0.0, 9.0), (3, 3), 9, 5.0, 1.0   # n_q < 50: skipped
    tm = tm + [tiny]
    s_old, _ = area.score_map_gpu_t(area.ref_spectra_gpu(R, rm), tm)
    s_new, _ = area.score_map_gpu_b(area.ref_spectra_gpu(R, rm), tm, batch_mb=256)
    assert torch.allclose(s_old, s_new, atol=1e-5)


def test_chunk_size_follows_window_and_budget():
    big = 5000 * 2501 * 8
    assert area._coarse_chunk(big, 1024) == 1                # 5000 px window: the sequential memory profile
    assert area._coarse_chunk(3000 * 1501 * 8, 1024) >= 4
    assert area._coarse_chunk(10, 1024) == 16


def test_cfog_batch_t_tensor_input_equals_list_input():
    rng = np.random.default_rng(2)
    imgs = [rng.random((60, 70)).astype(np.float32) for _ in range(3)]
    masks = [rng.random((60, 70)) > 0.1 for _ in range(3)]
    a = area.cfog_batch_t(imgs, masks)
    b = area.cfog_batch_t(torch.from_numpy(np.stack(imgs)), torch.from_numpy(np.stack(masks)))
    assert torch.equal(a, b)


def test_warp_batch_matches_cv2_turn():
    import cv2
    from high_alt.runner.matching.dense import _turn
    rng = np.random.default_rng(3)
    q = cv2.GaussianBlur(rng.random((120, 150)).astype(np.float32), (0, 0), 3)
    qm = np.ones(q.shape, bool)
    qm[:5] = False
    uav = (70.0, 55.0)
    rots = (-12.0, -3.0, 0.0, 6.0, 12.0)
    imgs, masks = area._warp_batch_gpu(torch.from_numpy(q), torch.from_numpy(qm), uav, rots)
    for i, r in enumerate(rots):
        qq, mm = _turn(q, qm, uav, r, 1.0)
        both = mm & masks[i].numpy()
        assert np.abs(qq[both] - imgs[i].numpy()[both]).max() < 0.02       # cv2's 1/32 px fixed-point interpolation
        assert (mm != masks[i].numpy()).mean() < 0.005                      # mask edges: a rim pixel at most


def _scene():
    from high_alt.image_proc.photo.geometry import FixedMountAdapter
    from high_alt.runner.pipeline import Frame
    from _synth import TextureMap, make_texture, ps_camera_guess, render_view
    mount = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)
    tm = TextureMap(make_texture(2000, seed=3), 1.0)
    cam, ad, h, att = ps_camera_guess(), FixedMountAdapter(mount), 300.0, (40.0, 3.0, -2.0)
    true_ne = np.array([120.0, -160.0])
    img, _ = render_view(tm, cam, ad.R_nc(*att), h, true_ne, rng=np.random.default_rng(0))
    return Frame(img, cam, att, h, ad), tm, true_ne


def _coarse(flags):
    fast.set_flags(flags)
    F, tm, true_ne = _scene()
    height_fn = lambda ne: np.full(len(ne), 300.0)        # noqa: E731  flat ground 300 m below the drone
    cands, info = area._coarse_search_bands(F, tm.sample, true_ne + np.array([300.0, 320.0]), 600.0, 2000,
                                            area.AREA_COARSE_ROTATIONS, 4, 60.0, height_fn, 3, 20.0, 0.5, 4.0, 1, 3.0)
    return cands, info, true_ne


def test_coarse_flags_give_the_coarse_peaks_of_the_unflagged_path():
    base, binfo, true_ne = _coarse("coarse_gpu")
    assert np.hypot(base[0]["ne"][0] - true_ne[0], base[0]["ne"][1] - true_ne[1]) < 30.0   # the scene is solvable
    for flags in ("coarse_gpu,coarse_keep_cache",
                  "coarse_gpu,coarse_batch_rot",
                  "coarse_gpu,coarse_gpu_templates",
                  "coarse_gpu,coarse_cpu_overlap",
                  "coarse_gpu,coarse_keep_cache,coarse_batch_rot,coarse_gpu_templates,coarse_cpu_overlap"):
        got, info, _ = _coarse(flags)
        assert info["n_tmpl"] == binfo["n_tmpl"], flags
        assert [c["ne"] for c in got[:2]] == [c["ne"] for c in base[:2]], flags
        assert [c["rot"] for c in got[:2]] == [c["rot"] for c in base[:2]], flags
        assert abs(got[0]["score"] - base[0]["score"]) < 5e-3, (flags, got[0]["score"], base[0]["score"])


def test_overlap_reports_itself_and_propagates_worker_errors(monkeypatch):
    _, info, _ = _coarse("coarse_gpu,coarse_cpu_overlap")
    assert info["tmpl_overlap"] is True
    _, info, _ = _coarse("coarse_gpu")
    assert info["tmpl_overlap"] is False

    def boom(*a, **k):
        raise RuntimeError("template worker failed")
    monkeypatch.setattr(area, "templates_gpu", boom)
    with pytest.raises(RuntimeError, match="template worker failed"):
        _coarse("coarse_gpu,coarse_cpu_overlap")
