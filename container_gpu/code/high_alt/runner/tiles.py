"""Compute the tile consensus of an answer, the evidence behind the `tile` refusal rule (reject.py).

A single whole-photo score can be carried by one ridge or road in a look-alike. Here the flattened photo is cut into
grid x grid overlapping tiles, each searched on its own within +-search_m of the answer; each best match is a vote.
At the true place most tiles agree, at a look-alike they scatter (Hough-style spatial verification).

consensus = share of tiles whose vote lands within tol_sigma x PS sigma of the answer. Fewer than MIN_TILES valid
tiles give no match (tile_cons 0.0).
"""
from __future__ import annotations

import numpy as np

from high_alt.runner.matching.dense import RefFFT, _turn, match_masks, match_translation
from high_alt.common import fast as _fast
from high_alt.common.scoring import ps_sigma
from high_alt.runner.pipeline import localize_dense, reference_window

TILE_GRID = 3          # 3 x 3 tiles
TILE_FRAC = 0.50       # tile side as a fraction of the frame side (neighbours overlap)
TILE_SEARCH_M = 250.0  # +-m around the answer; scaled by max(1, (h / fx) / 7.9 m) via h_scaled
TILE_TOL_SIGMA = 2.0   # a vote agrees within 2 PS sigma of the answer
MIN_TILES = 5          # valid tiles (the consensus denominator) needed, else no match


def _consensus(v, h, fx, tol_sigma):
    """Return tile_cons, tile_n and tile_votes from votes v ([dn, de, score, ratio] each); tile_cons 0.0 below MIN_TILES."""
    a = np.asarray(v, float)
    votes = [[round(x, 1) for x in r[:2]] + [round(r[2], 4), round(r[3], 3)] for r in v]
    if len(v) < MIN_TILES:
        return dict(tile_cons=0.0, tile_n=len(v), tile_votes=votes)
    tol = tol_sigma * float(ps_sigma(h, fx))
    return dict(tile_cons=float((np.hypot(a[:, 0], a[:, 1]) <= tol).mean()), tile_n=len(v), tile_votes=votes)


def tile_votes(frame, ref_sampler, est_ne, rot, gsd, max_off_nadir_deg=60.0, search_m=None,
               grid=TILE_GRID, frac=TILE_FRAC, min_fill=0.5):
    """Return the tile votes of the flattened frame, turned by rot degrees, in a +-search_m window around est_ne.

    Each vote is [dn, de, score, ratio]: vote minus est_ne (map frame, metres), peak score, peak / second peak.
    """
    from high_alt.runner.area import features, flatten
    from high_alt.runner.pipeline import FLAT_CACHE, _cache_on, turned_features
    q, qm, uav = flatten(frame, gsd, max_off_nadir_deg)
    if _cache_on() and FLAT_CACHE.turn_store(q) is not None:
        # tmpl_cache: the precise check has already computed this turn.
        qq, mm, Q = turned_features(q, qm, uav, rot, 1.0, features)
        if not mm.any():
            return []
    else:
        qq, mm = _turn(q, qm, uav, rot, 1.0)
        if not mm.any():
            return []
        Q = features(qq, mm)
    if search_m is None:
        from high_alt.runner.area import h_scaled
        search_m = h_scaled(TILE_SEARCH_M, frame.h, fx=frame.cam.fx)
    win = reference_window(frame, est_ne, gsd, search_m, max_off_nadir_deg)
    ref, rv = ref_sampler(win)
    if not np.any(rv):
        return []
    rf = RefFFT(features(ref, rv), rv)
    ys, xs = np.nonzero(mm)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    th, tw = max(8, int((y1 - y0) * frac)), max(8, int((x1 - x0) * frac))
    out = []
    masks = []
    for yc in np.linspace(y0 + th / 2, y1 - th / 2, grid):
        for xc in np.linspace(x0 + tw / 2, x1 - tw / 2, grid):
            ya, xa = int(round(yc - th / 2)), int(round(xc - tw / 2))
            m = np.zeros_like(mm)
            m[ya:ya + th, xa:xa + tw] = mm[ya:ya + th, xa:xa + tw]
            if m.sum() < min_fill * th * tw:
                continue
            masks.append(m)
    if _fast.ON.get("batch_tiles") and rf.dev == "cuda":
        rs = match_masks(Q, masks, rf, min_overlap=0.5, exclude_px=5)       # one batched FFT pass
    else:
        rs = [match_translation(None, m, None, None, Qdesc=Q, min_overlap=0.5, ref_fft=rf, exclude_px=5) for m in masks]
    for r in rs:
        if r is None:
            continue
        ne = win.px_to_ne(np.asarray(uav, float) + np.array([r["dx"], r["dy"]]))[0]
        out.append([float(ne[0] - est_ne[0]), float(ne[1] - est_ne[1]), float(r["score"]), float(r["ratio"])])
    return out


def answer_consensus(frame_fn, ref_sampler, answer_ne, fine_m, rotations, max_off_nadir_deg=60.0,
                     tol_sigma=TILE_TOL_SIGMA, min_height_m=20.0, anchor=None):
    """Re-run the precise check at the answer for its exact position and turn, then let the tiles vote around it.

    Return dict(tile_cons, tile_n, tile_votes); tile_cons is 0.0 when nothing matched.
    """
    Fa = frame_fn(np.asarray(answer_ne, float))
    if not np.isfinite(Fa.h) or Fa.h < min_height_m:
        return dict(tile_cons=0.0, tile_n=0, tile_votes=[])
    gsd = Fa.h / Fa.cam.fx
    from high_alt.runner.area import features
    if anchor is not None:
        # tile_reanchor: reuse the height sweep winner's position and turn instead of a new precise check.
        est, rot = np.asarray(anchor[0], float), float(anchor[1])
    else:
        from high_alt.runner.area import h_scaled
        d = localize_dense(Fa, ref_sampler, tuple(np.asarray(answer_ne, float)), gsd, search_m=h_scaled(fine_m, Fa.h, fx=Fa.cam.fx),
                           max_off_nadir_deg=max_off_nadir_deg, crop_test=False, rotations=rotations, scales=(1.0,),
                           feat=features, try_search="c2f")
        if not d.get("success"):
            return dict(tile_cons=0.0, tile_n=0, tile_votes=[])
        est, rot = np.array([d["est_n"], d["est_e"]]), float(d["dense_rot"])
    v = tile_votes(Fa, ref_sampler, est, rot, gsd, max_off_nadir_deg)
    if not v:
        return dict(tile_cons=0.0, tile_n=0, tile_votes=[])
    return _consensus(v, Fa.h, Fa.cam.fx, tol_sigma)


def coarse_consensus(frame_fn, ref_sampler, peak_ne, rot, max_off_nadir_deg=60.0, tol_sigma=TILE_TOL_SIGMA, min_height_m=20.0):
    """Compute the consensus as answer_consensus does, without the precise stage (no_fine): tiles vote around the best
    coarse peak with its turn `rot`."""
    ne = np.asarray(peak_ne, float)
    Fa = frame_fn(ne)
    if not np.isfinite(Fa.h) or Fa.h < min_height_m:
        return dict(tile_cons=0.0, tile_n=0, tile_votes=[])
    v = tile_votes(Fa, ref_sampler, ne, float(rot), Fa.h / Fa.cam.fx, max_off_nadir_deg)
    if not v:
        return dict(tile_cons=0.0, tile_n=0, tile_votes=[])
    return _consensus(v, Fa.h, Fa.cam.fx, tol_sigma)
