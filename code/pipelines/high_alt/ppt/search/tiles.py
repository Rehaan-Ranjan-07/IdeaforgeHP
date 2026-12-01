"""Tile consensus of an answer: the evidence behind the `tile` refusal rule (ppt.search.reject).

The coarse and fine CFOG scores are one number for the whole photo, so one strong ridge or road can carry a look-alike.
Here the flattened photo is cut into grid x grid overlapping tiles (frac of the frame side each) and EVERY TILE IS SEARCHED
ON ITS OWN over a wide window (+-search_m, 4 sigma in tile_cache_sigma; was 250 m) around the answer. Each tile's best match is a vote for where the drone
is. At the true place most tiles vote for the same spot; at a look-alike only the tiles holding the shared feature do and
the rest scatter (spatial verification / Hough voting, as in keypoint matching with SIFT + RANSAC).

consensus = share of the tiles whose vote lands within tol_sigma x PS sigma of the answer.
Tested 27 Nov 2026 (reports/tile_consensus_report.md; experiment code scripts/tile_consensus.py, same maths):
answer iff consensus >= 4/9 at tol 2 sigma -> Rajasthan 500-2000 m 61.7% -> 73.2% of max score, Changsha 24.0% -> 57.5%.
"""
from __future__ import annotations

import numpy as np

from ..matching.dense import RefFFT, _turn, match_masks, match_translation
from .. import fast as _fast
from ..scoring import ps_sigma
from .pipeline import localize_dense, reference_window

TILE_GRID = 3          # 3 x 3 tiles
TILE_FRAC = 0.50       # tile side = 50% of the frame side (neighbours overlap; tile_cache_sigma, was 45%)
TILE_SEARCH_SIGMA = 4.0  # each tile searches +-4 sigma (PS sigma at the frame's height) around the answer (was +-250 m)
TILE_TOL_SIGMA = 2.0   # a vote agrees if it lands within 2 PS sigma of the answer


def tile_votes(frame, ref_sampler, est_ne, rot, gsd, max_off_nadir_deg=60.0, search_m=None,
               grid=TILE_GRID, frac=TILE_FRAC, min_fill=0.5):
    """Votes of the grid x grid tiles of the flattened frame (turned by rot deg) in a +-search_m window around est_ne.
    Returns a list of [dn, de, score, ratio]: tile vote minus est_ne (map-frame metres), tile peak score, peak / second."""
    from .area import features, flatten
    from .pipeline import FLAT_CACHE, _cache_on, turned_features
    q, qm, uav = flatten(frame, gsd, max_off_nadir_deg)
    if _cache_on() and FLAT_CACHE.turn_store(q) is not None:
        # FAST tmpl_cache: the turned frame + CFOG of this turn were already made by a precise check (same call)
        qq, mm, Q = turned_features(q, qm, uav, rot, 1.0, features)
        if not mm.any():
            return []
    else:
        qq, mm = _turn(q, qm, uav, rot, 1.0)
        if not mm.any():
            return []
        Q = features(qq, mm)
    if search_m is None:                      # tile_cache_sigma: +-4 sigma at the frame's height
        search_m = TILE_SEARCH_SIGMA * float(ps_sigma(frame.h, frame.cam.fx))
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
        rs = match_masks(Q, masks, rf, min_overlap=0.5, exclude_px=5)       # the tiles in one batched FFT pass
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
    """Tile consensus of an answer: repeat the precise check at the answer (same frame with the ground height there, same
    +-fine_m window, same turn walk) for its exact position and turn, then let the tiles vote around it.
    Returns dict(tile_cons, tile_n, tile_votes) (tile_cons 0.0 when nothing could be matched)."""
    Fa = frame_fn(np.asarray(answer_ne, float))
    if not np.isfinite(Fa.h) or Fa.h < min_height_m:
        return dict(tile_cons=0.0, tile_n=0, tile_votes=[])
    gsd = Fa.h / Fa.cam.fx
    from .area import FINE_SIGMA, features
    if anchor is not None:
        # FAST tile_reanchor: the height sweep's winner already gave this position + turn (its precise check, before the
        # tilt refinement) -> no new precise check
        est, rot = np.asarray(anchor[0], float), float(anchor[1])
    else:
        fm = fine_m if fine_m else FINE_SIGMA * float(ps_sigma(Fa.h, Fa.cam.fx))   # tile_cache_sigma: 2 sigma
        d = localize_dense(Fa, ref_sampler, tuple(np.asarray(answer_ne, float)), gsd, search_m=fm,
                           max_off_nadir_deg=max_off_nadir_deg, crop_test=False, rotations=rotations, scales=(1.0,),
                           feat=features, try_search="c2f")
        if not d.get("success"):
            return dict(tile_cons=0.0, tile_n=0, tile_votes=[])
        est, rot = np.array([d["est_n"], d["est_e"]]), float(d["dense_rot"])
    v = tile_votes(Fa, ref_sampler, est, rot, gsd, max_off_nadir_deg)
    if not v:
        return dict(tile_cons=0.0, tile_n=0, tile_votes=[])
    a = np.asarray(v, float)
    tol = tol_sigma * float(ps_sigma(Fa.h, Fa.cam.fx))
    cons = float((np.hypot(a[:, 0], a[:, 1]) <= tol).mean())
    return dict(tile_cons=cons, tile_n=len(v), tile_votes=[[round(x, 1) for x in r[:2]] + [round(r[2], 4), round(r[3], 3)]
                                                         for r in v])


def coarse_consensus(frame_fn, ref_sampler, peak_ne, rot, max_off_nadir_deg=60.0, tol_sigma=TILE_TOL_SIGMA, min_height_m=20.0):
    """Tile consensus WITHOUT the precise stage (Locator(no_fine=True)): the tiles vote around the best COARSE peak, with the
    coarse peak's own turn `rot`; nothing is re-searched. Same votes, same tolerance (tol_sigma x PS sigma of the height
    there) and same return dict as answer_consensus (tile_cons 0.0 when nothing could be matched)."""
    ne = np.asarray(peak_ne, float)
    Fa = frame_fn(ne)
    if not np.isfinite(Fa.h) or Fa.h < min_height_m:
        return dict(tile_cons=0.0, tile_n=0, tile_votes=[])
    v = tile_votes(Fa, ref_sampler, ne, float(rot), Fa.h / Fa.cam.fx, max_off_nadir_deg)
    if not v:
        return dict(tile_cons=0.0, tile_n=0, tile_votes=[])
    a = np.asarray(v, float)
    tol = tol_sigma * float(ps_sigma(Fa.h, Fa.cam.fx))
    cons = float((np.hypot(a[:, 0], a[:, 1]) <= tol).mean())
    return dict(tile_cons=cons, tile_n=len(v), tile_votes=[[round(x, 1) for x in r[:2]] + [round(r[2], 4), round(r[3], 3)]
                                                         for r in v])
