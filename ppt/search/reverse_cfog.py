"""Reverse CFOG among the top coarse candidates (used when the relative-gap rule says the coarse winner is not clear).

Input: the coarse candidates (map-frame position `ne`, coarse score, turn `rot`), in coarse-score order. NO fine search and NO crop test.

For each of the first `topn` candidates:
  1. the photo is flattened (north-up, ground pixel = h / fx) and turned by the candidate's coarse turn;
  2. the map crop under the photo's footprint centred on the candidate's coarse position is cut at the same pixel grid;
  3. CFOG features (the pipeline's edge-direction features) of the photo and of the map crop.
For every PAIR of candidates (A, B):
  4. window w = n / frac (n = shorter side of the photo footprint): the window where the CFOG features of the two map crops agree
     LEAST (lowest local ZNCC, mean over the 9 channels) and that is valid in both crops and in the photo;
  5. each candidate's map window (its CFOG) is a TEMPLATE; it is searched in the photo's CFOG (mean over the channels of the per-channel
     zero-mean normalised correlation) within +-loc_px of the expected place; the best score is the candidate's patch score in this pair;
     the candidate with the higher patch score wins the pair.
Selection: "patch" (default) = the candidate with the highest mean patch score over its pairs; "wins" = most pair wins (ties: patch score).
Nothing is trained or fitted; no score threshold is applied here.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..matching.dense import _turn
from ..photo.rectify import footprint_window, rectify
from .area import features


def _local_zncc(RA, RB, w):
    """window-centred ZNCC of two feature maps, mean over the channels"""
    zs = []
    for ch in range(RA.shape[-1]):
        A = RA[..., ch].astype(np.float32)
        B = RB[..., ch].astype(np.float32)

        def box(X):
            return cv2.boxFilter(X, -1, (w, w), normalize=True, borderType=cv2.BORDER_REFLECT)

        ma, mb = box(A), box(B)
        cov = box(A * B) - ma * mb
        va = box(A * A) - ma * ma
        vb = box(B * B) - mb * mb
        zs.append(cov / np.sqrt(np.maximum(va * vb, 1e-10)))
    return np.mean(zs, axis=0)


def _lowest_window(Z, V, w):
    """top-left (x, y) and value of the fully valid w x w window with the lowest ZNCC, or None"""
    f = cv2.boxFilter(V.astype(np.float32), -1, (w, w), normalize=True, borderType=cv2.BORDER_CONSTANT)
    H, W = V.shape
    ok = f >= 0.999
    ok[:w // 2, :] = False
    ok[H - w // 2:, :] = False
    ok[:, :w // 2] = False
    ok[:, W - w // 2:] = False
    sc = np.where(ok, -Z, -9.0)
    iy, ix = np.unravel_index(int(np.argmax(sc)), sc.shape)
    if sc[iy, ix] <= -9:
        return None
    return int(ix - w // 2), int(iy - w // 2), float(Z[iy, ix])


def _patch_score(Q, T, x0, y0, w, loc_px):
    """best mean-over-channels ZNCC of template T (w x w) in the photo features Q, top-left within +-loc_px of (x0, y0)"""
    H, W = Q.shape[:2]
    xa, xb = max(0, x0 - loc_px), min(W - w, x0 + loc_px)
    ya, yb = max(0, y0 - loc_px), min(H - w, y0 + loc_px)
    S = Q[ya:yb + w, xa:xb + w]
    res = np.mean([cv2.matchTemplate(S[..., c].astype(np.float32), T[..., c].astype(np.float32), cv2.TM_CCOEFF_NORMED)
                   for c in range(S.shape[-1])], axis=0)
    return float(res.max())


def _prepare(c, frame_fn, ref_sampler, max_off_nadir_deg, min_height_m=20.0):
    """features of the turned photo and of the map crop under it for one coarse candidate (None if it cannot be built)"""
    Fc = frame_fn(c["ne"])
    if not np.isfinite(Fc.h) or Fc.h < min_height_m:
        return None
    gsd = Fc.h / Fc.cam.fx
    R = Fc.adapter.R_nc(*Fc.att)
    win = footprint_window(Fc.cam, R, Fc.h, gsd, max_off_nadir_deg)
    q, qm = rectify(Fc.img, Fc.cam, R, Fc.h, win, max_off_nadir_deg)
    qm &= (q > 0) if q.ndim == 2 else (q.max(-1) > 0)
    qq, mm = _turn(q, qm, win.origin_px, float(c.get("rot", 0.0)), 1.0)
    mp, mv = ref_sampler(win.shifted(-c["ne"][0], -c["ne"][1]))
    if mp.shape[:2] != qq.shape[:2]:
        return None
    valid = mm & mv
    if valid.sum() < 2000:
        return None
    return dict(Q=features(qq, mm, 9, 1.0, 2.5), R=features(mp, valid, 9, 1.0, 2.5), mm=mm, mv=mv)


def reverse_cfog(cands, frame_fn, ref_sampler, topn: int = 4, frac: int = 4, loc_px: int = 8, select: str = "patch",
                 max_off_nadir_deg: float = 60.0) -> dict:
    """Pick one of the first `topn` coarse candidates. Returns dict(winner (index into `cands`, or None), used (indices into `cands`),
    patch (mean patch score per used candidate), wins (pair wins per used candidate), pairs (list of dicts))."""
    assert select in ("patch", "wins"), select
    used, items = [], []
    for i, c in enumerate(cands[:int(topn)]):
        it = _prepare(c, frame_fn, ref_sampler, max_off_nadir_deg)
        if it is not None:
            used.append(i)
            items.append(it)
    out = dict(winner=None, used=used, patch=[], wins=[], pairs=[])
    if not items:
        return out
    if len(items) == 1:
        out.update(winner=used[0], patch=[float("nan")], wins=[0])
        return out
    mm = items[0]["mm"]
    ys, xs = np.nonzero(mm)
    n = int(min(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1))
    w = max(12, n // int(frac))
    wins = np.zeros(len(items), int)
    sc = [[] for _ in items]
    for ia in range(len(items)):
        for ib in range(ia + 1, len(items)):
            A, B = items[ia], items[ib]
            Z = _local_zncc(A["R"], B["R"], w)
            win = _lowest_window(Z, mm & A["mv"] & B["mv"], w)
            if win is None:
                continue
            x0, y0, z = win
            sa = _patch_score(A["Q"], A["R"][y0:y0 + w, x0:x0 + w], x0, y0, w, loc_px)
            sb = _patch_score(B["Q"], B["R"][y0:y0 + w, x0:x0 + w], x0, y0, w, loc_px)
            wins[ia if sa >= sb else ib] += 1
            sc[ia].append(sa)
            sc[ib].append(sb)
            out["pairs"].append(dict(a=used[ia], b=used[ib], w=int(w), x=x0, y=y0, z_maps=z, sa=sa, sb=sb))
    patch = np.array([np.mean(s) if s else -1.0 for s in sc])
    out.update(patch=[float(v) for v in patch], wins=[int(v) for v in wins])
    if select == "patch":
        k = int(np.argmax(patch))
    else:
        top = np.flatnonzero(wins == wins.max())
        k = int(top[np.argmax(patch[top])])
    out["winner"] = used[k]
    return out
