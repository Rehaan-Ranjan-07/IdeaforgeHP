"""Tests for the whole-area search: GPU scoring, map reading, pooled features, the coarse-rank winner, the re-check."""
import numpy as np
import pytest

from pipelines.high_alt.ppt.photo.rectify import Window


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not _cuda(), reason="needs CUDA")
def test_score_map_matches_coarse_peaks():
    """Drone-pixel score map (one band) finds the same best spot as the template-origin peaks."""
    from pipelines.high_alt.ppt.search.area import coarse_peaks_gpu, peaks_gpu, ref_spectra_gpu, score_map_gpu
    rng = np.random.default_rng(2)
    R = rng.standard_normal((300, 320, 9)).astype(np.float32)
    rm = np.ones((300, 320), bool)
    Q = R[100:160, 50:130].copy()
    qm = np.ones(Q.shape[:2], np.float32)
    Qz = (Q - Q.mean((0, 1))) * qm[..., None]
    old = coarse_peaks_gpu(R, rm, [(Qz, qm, 0)], 3, 10)
    s, _ = score_map_gpu(ref_spectra_gpu(R, rm), [(Qz, qm, 0, (7, 11), 0)])
    new = peaks_gpu(s, 3, 10)
    assert (old[0][0], old[0][1]) == (50, 100)
    assert (new[0][0], new[0][1]) == (50 + 7, 100 + 11)
    assert abs(old[0][2] - new[0][2]) < 1e-5


def _write_tif(path, img, res=0.5):
    import rasterio
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", width=img.shape[1], height=img.shape[0], count=1,
                       dtype=img.dtype, crs="EPSG:32643", transform=from_origin(300000, 2120000, res, res)) as d:
        d.write(img, 1)


def test_big_window_read_matches_small_path(tmp_path):
    """The big-window path (clipped read + one affine warp) gives the same picture as the per-row-block remap path."""
    import cv2
    from pipelines.high_alt.ppt.maps.geo import LocalFrame, OrthoRaster
    rng = np.random.default_rng(3)
    img = cv2.GaussianBlur(rng.integers(1, 255, (3000, 3000)).astype(np.float32), (0, 0), 6)
    img = cv2.normalize(img, None, 1, 255, cv2.NORM_MINMAX).astype(np.uint8)
    p = tmp_path / "m.tif"
    _write_tif(p, img)
    r = OrthoRaster(p)
    from pyproj import Transformer
    lon, lat = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True).transform(300750, 2119250)
    fr = LocalFrame(lat, lon, r.crs)
    w = Window.centered(1.6, 2100, 2100)       # 4.4 Mpx: big-window path; partly outside the raster
    big, bv = r.sample_window(fr, w)
    OrthoRaster.PYRAMID_MIN_PX = 10 ** 12
    try:
        small, sv = r.sample_window(fr, w)
    finally:
        OrthoRaster.PYRAMID_MIN_PX = 4_000_000
    m = bv & sv
    assert m.mean() > 0.15 and (bv != sv).mean() < 0.01      # ~20% of the window lies on the 1.5 km test map
    c = np.corrcoef(big[m].astype(float), small[m].astype(float))[0, 1]
    assert c > 0.98


@pytest.mark.skipif(not _cuda(), reason="needs CUDA")
def test_pooled_map_features_tiles_match_one_tile(tmp_path):
    """Pooled coarse features built tile by tile equal the single-tile result (tile stitching + fine/coarse grid)."""
    import cv2
    from pipelines.high_alt.ppt.search.area import pooled_map_features
    from pipelines.high_alt.ppt.maps.geo import LocalFrame, OrthoRaster
    from pyproj import Transformer
    rng = np.random.default_rng(4)
    img = cv2.GaussianBlur(rng.integers(1, 255, (2400, 2400)).astype(np.float32), (0, 0), 3)
    img = cv2.normalize(img, None, 1, 255, cv2.NORM_MINMAX).astype(np.uint8)
    p = tmp_path / "m.tif"
    _write_tif(p, img)
    r = OrthoRaster(p)
    lon, lat = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True).transform(300600, 2119400)
    fr = LocalFrame(lat, lon, r.crs)
    w = Window.centered(2.0, 300, 280)                  # 600 x 560 m, fully on the 1.2 km map
    a, av = pooled_map_features(lambda ww: r.sample_window(fr, ww), w, 2, 3.0, tile=4096)   # one tile
    b, bv = pooled_map_features(lambda ww: r.sample_window(fr, ww), w, 2, 3.0, tile=128)    # 64 cells per tile
    a, b = a.cpu().numpy(), b.cpu().numpy()
    m = av & bv
    m[:4], m[-4:], m[:, :4], m[:, -4:] = False, False, False, False
    assert m.mean() > 0.8
    assert np.corrcoef(a[m].ravel(), b[m].ravel())[0, 1] > 0.98


@pytest.mark.skipif(not _cuda(), reason="needs CUDA")
def test_area_localize_end_to_end_synthetic():
    """Whole-area search through its full path (coarse -> precise checks of the top K -> coarse rank -> re-check ->
    refine) on a synthetic map: start ~650 m off -> finds the drone, decided by the coarse score."""
    from pipelines.high_alt.ppt.search.area import area_localize
    from pipelines.high_alt.ppt.photo.geometry import FixedMountAdapter
    from pipelines.high_alt.ppt.search.pipeline import Frame
    from _synth import TextureMap, make_texture, ps_camera_guess, render_view
    mount = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)   # PS mounting (ppt.search.locate.R_BC_PS)
    tm = TextureMap(make_texture(2400, seed=3), 1.0)               # 2.4 x 2.4 km, origin at the centre
    cam, ad, h, att = ps_camera_guess(), FixedMountAdapter(mount), 300.0, (40.0, 3.0, -2.0)
    true_ne = np.array([150.0, -200.0])
    img, _ = render_view(tm, cam, ad.R_nc(*att), h, true_ne, rng=np.random.default_rng(0))
    F = Frame(img, cam, att, h, ad)
    start = true_ne + np.array([450.0, 470.0])
    res = area_localize(lambda ne: F, tm.sample, start, 800.0, max_px=2000, topk=4, scales=(0.97, 1.0, 1.03))
    assert res["candidates"] and "fine_score" in res["candidates"][0]
    assert res["success"] and res["decided_by"] == "coarse", res.get("info")
    err = float(np.hypot(res["est_n"] - true_ne[0], res["est_e"] - true_ne[1]))
    assert err < 5.0, err


@pytest.mark.skipif(not _cuda(), reason="needs CUDA")
def test_topk_one_still_gives_two_coarse_peaks():
    """The refusal rule needs s1 and s2 whatever K is: the coarse step keeps max(K, 2) peaks, only K are checked."""
    from pipelines.high_alt.ppt.search.area import area_coarse, area_fine
    from pipelines.high_alt.ppt.photo.geometry import FixedMountAdapter
    from pipelines.high_alt.ppt.search.pipeline import Frame
    from _synth import TextureMap, make_texture, ps_camera_guess, render_view
    mount = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)
    tm = TextureMap(make_texture(2400, seed=3), 1.0)
    cam, ad, h, att = ps_camera_guess(), FixedMountAdapter(mount), 300.0, (40.0, 3.0, -2.0)
    true_ne = np.array([150.0, -200.0])
    img, _ = render_view(tm, cam, ad.R_nc(*att), h, true_ne, rng=np.random.default_rng(0))
    F = Frame(img, cam, att, h, ad)
    cands, info = area_coarse(lambda ne: F, tm.sample, true_ne + np.array([450.0, 470.0]), 800.0, topk=1, max_px=2000)
    assert len(cands) == 2 and cands[0]["score"] >= cands[1]["score"]
    res = area_fine(cands, info, lambda ne: F, tm.sample, topk=1)
    assert [("fine_ok" in c) for c in cands] == [True, False] and res["success"]


def test_recheck_decision_logic():
    """Pure decision of the re-check around the winner."""
    from pipelines.high_alt.ppt.search.area import recheck_decision
    kw = dict(near_m=16.0, min_score=0.10, crop_lim_m=5.0, margin=0.03)
    assert recheck_decision(0.30, np.nan, np.nan, rc_crop_m=np.nan, **kw) == ("failed", False)
    assert recheck_decision(0.30, 0.31, 8.0, rc_crop_m=np.nan, **kw) == ("confirmed", False)    # itself
    assert recheck_decision(0.30, 0.25, 80.0, rc_crop_m=np.nan, **kw) == ("confirmed", False)   # lower
    assert recheck_decision(0.36, 0.43, 77.0, rc_crop_m=2.0, **kw) == ("moved", True)           # Changsha 0072
    assert recheck_decision(0.36, 0.43, 77.0, rc_crop_m=9.0, **kw) == ("kept", False)           # crop
    assert recheck_decision(0.36, 0.37, 77.0, rc_crop_m=2.0, **kw) == ("kept", False)           # margin
    assert recheck_decision(0.36, 0.43, 77.0, rc_crop_m=2.0, near_m=16.0, min_score=0.10, crop_lim_m=5.0) == ("moved", True)
    # default margin is 0 (29 Nov 2026): any higher-scoring spot that passes the bar + crop test moves the answer
    assert recheck_decision(0.36, 0.37, 77.0, rc_crop_m=2.0, near_m=16.0, min_score=0.10, crop_lim_m=5.0) == ("moved", True)
    assert recheck_decision(0.36, 0.36, 77.0, rc_crop_m=2.0, near_m=16.0, min_score=0.10, crop_lim_m=5.0) == ("confirmed", False)


@pytest.fixture(scope="module")
def lookalike_scene():
    """Synthetic map (1 km, 0.5 m) with a WEAKER copy of the drone's ground patch 250 m east of the true spot, and a
    frame rendered at the true spot (60 m, PS camera, straight down)."""
    from pipelines.high_alt.ppt.photo.geometry import FixedMountAdapter
    from pipelines.high_alt.ppt.search.pipeline import Frame
    from _synth import TextureMap, make_texture, ps_camera_guess, render_view
    g, n = 0.5, 2000
    img = make_texture(n, seed=5).astype(np.float32)
    other = make_texture(n, seed=11).astype(np.float32)
    true_ne, look_ne = np.array([0.0, -150.0]), np.array([0.0, 100.0])
    c0 = (n - 1) / 2
    def px(ne):
        return int(round(-ne[0] / g + c0)), int(round(ne[1] / g + c0))
    half = int(130 / g)                                             # 260 m patch (frame footprint ~125 x 90 m)
    (rt, ct), (rl, cl) = px(true_ne), px(look_ne)
    patch = img[rt - half:rt + half, ct - half:ct + half]
    img[rl - half:rl + half, cl - half:cl + half] = 0.55 * patch + 0.45 * other[rl - half:rl + half, cl - half:cl + half]
    tm = TextureMap(img.clip(0, 255).astype(np.uint8), g)
    mount = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)
    cam, ad, h, att = ps_camera_guess(), FixedMountAdapter(mount), 60.0, (0.0, 0.0, 0.0)
    frame_img, _ = render_view(tm, cam, ad.R_nc(*att), h, true_ne, rng=np.random.default_rng(1))
    return tm, Frame(frame_img, cam, att, h, ad), true_ne, look_ne


def _boxed_area(tm, F, start, recheck_m, min_score=0.05, winner="checked", topk=1):
    """Area search boxed in around `start` (60 m square, one candidate checked, +-20 m fine window): the re-check
    (+-300 m) is the only step that can see anything 250 m away."""
    from pipelines.high_alt.ppt.search.area import area_localize
    return area_localize(lambda ne: F, tm.sample, start, 60.0, max_px=240, topk=topk, fine_search_m=20.0,
                         min_score=min_score, crop_max_m=60.0, rotations=(0.0,), coarse_rotations=(0.0,), refine=False,
                         recheck_m=recheck_m, winner=winner)


def test_recheck_confirms_true_winner(lookalike_scene):
    tm, F, true_ne, look_ne = lookalike_scene
    r = _boxed_area(tm, F, true_ne + 10.0, 300.0)
    assert r["success"] and r["decided_by"] == "coarse" and r["info"]["recheck_action"] == "confirmed", r["info"]
    assert np.hypot(r["est_n"] - true_ne[0], r["est_e"] - true_ne[1]) < 3.0


def test_recheck_moves_off_a_lookalike_winner(lookalike_scene):
    tm, F, true_ne, look_ne = lookalike_scene
    base = _boxed_area(tm, F, look_ne, 0.0)                           # without re-check: the look-alike is answered
    assert base["success"] and np.hypot(base["est_n"] - look_ne[0], base["est_e"] - look_ne[1]) < 5.0, base["info"]
    mov = _boxed_area(tm, F, look_ne, 300.0)
    inf = mov["info"]
    assert mov["success"] and inf["recheck_action"] == "moved", inf
    assert inf["recheck_score"] > inf["recheck_winner_score"] and 230 < inf["recheck_dist_m"] < 270, inf
    assert np.hypot(mov["est_n"] - true_ne[0], mov["est_e"] - true_ne[1]) < 3.0


def test_no_candidate_passing_still_answers(lookalike_scene):
    """No candidate passes the score bar: the highest coarse score among the matched ones is still answered
    (decided_by "no_pass"), no re-check runs, and its crop spread is measured for the log."""
    tm, F, true_ne, _ = lookalike_scene
    r = _boxed_area(tm, F, true_ne + 10.0, 300.0, min_score=0.99)
    assert r["success"] and r["decided_by"] == "no_pass" and "recheck_action" not in r["info"], r["info"]
    assert np.isfinite(r["crop_max_m"])
    assert np.hypot(r["est_n"] - true_ne[0], r["est_e"] - true_ne[1]) < 3.0


# ----------------------------------------------------------------- winner = coarse rank 1 (relgap pipeline, 29 Nov 2026)
def test_rank1_checks_only_rank1(lookalike_scene):
    """winner="rank1": only coarse rank 1 gets the precise check, whatever topk is; decided_by "rank1"."""
    tm, F, true_ne, _ = lookalike_scene
    r = _boxed_area(tm, F, true_ne + 10.0, 300.0, winner="rank1", topk=2)
    assert r["success"] and r["decided_by"] == "rank1", r["info"]
    assert len(r["candidates"]) == 1 and r["candidates"][0]["fine_ok"]
    assert np.hypot(r["est_n"] - true_ne[0], r["est_e"] - true_ne[1]) < 3.0


def test_rank1_answers_and_rechecks_without_passing_the_bar(lookalike_scene):
    """winner="rank1": rank 1 is answered even when it fails the score bar, and the re-check still runs around it."""
    tm, F, true_ne, _ = lookalike_scene
    r = _boxed_area(tm, F, true_ne + 10.0, 300.0, min_score=0.99, winner="rank1")
    assert r["success"] and r["decided_by"] == "rank1" and r["info"]["recheck_action"] == "confirmed", r["info"]
    assert np.hypot(r["est_n"] - true_ne[0], r["est_e"] - true_ne[1]) < 3.0


def test_rank1_recheck_moves_off_a_lookalike(lookalike_scene):
    """winner="rank1" on a look-alike: the +-250 m re-check moves to the true spot (higher score, passes bar + crop)."""
    tm, F, true_ne, look_ne = lookalike_scene
    r = _boxed_area(tm, F, look_ne, 300.0, winner="rank1")
    inf = r["info"]
    assert r["success"] and r["decided_by"] == "rank1" and inf["recheck_action"] == "moved", inf
    assert np.hypot(r["est_n"] - true_ne[0], r["est_e"] - true_ne[1]) < 3.0


def test_winner_mode_is_checked():
    from pipelines.high_alt.ppt.search.area import area_fine
    with pytest.raises(ValueError):
        area_fine([], {"_F0": object()}, None, None, winner="best")
