"""Sub-squares of the north-up frame, and the vote that turns their hits into one guess for the frame centre.

A wrong place rarely matches several sub-squares in the right relative positions; the right place
collects a vote from each, even when the whole-frame search ranked it low.

The frame is the centre square (320 x 320 covering the query footprint), within x1.19 of the
retrieval level's footprint T (ladder step sqrt(2)), so a fixed T2 / 2 grid would yield only the
centre crop. crop_grid() spreads as many offsets as fit, step at most STEP_FRAC x T2, and degrades
to the single centre crop. T2 sits two levels below the query's level (LEVEL_GAP = 2 in q04_vote_cfog.py).

cv2 is imported inside the functions (see low_alt/__init__.py).
"""
import math

import numpy as np

STEP_FRAC = 0.5          # crop step as a fraction of the crop side
MIN_VALID = 0.9          # a crop is used only if this much of it is surveyed ground
VOTE_WEIGHT_C = 5.0      # a hit at rank r is worth 1 / (r + VOTE_WEIGHT_C)


def cut(base, bg, oe, on, side_e, side_n, out_w, out_h, interp=None, clip=None):
    """North-up crop of side_e x side_n metres centred (oe, on) m from `base`'s centre, resampled to out_w x out_h.

    base: north-up image at bg m/px. clip: (lo, hi) to clamp bicubic overshoot, or None.
    """
    import cv2
    interp = cv2.INTER_CUBIC if interp is None else interp
    h, w = base.shape
    g = side_e / out_w                                                # output m/px (square pixels)
    src = base.astype(np.float32)
    if g / bg > 1.5:                                                  # downsampling: anti-alias first
        src = cv2.GaussianBlur(src, (0, 0), g / bg / 2.5)
    M = np.array([[g / bg, 0, (w - 1) / 2 + oe / bg - (out_w - 1) / 2 * g / bg],
                  [0, g / bg, (h - 1) / 2 - on / bg - (out_h - 1) / 2 * g / bg]], np.float32)
    out = cv2.warpAffine(src, M, (out_w, out_h), flags=interp | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    return out if clip is None else out.clip(*clip)


def crop_grid(frame_w_m, frame_h_m, side_m, step_frac=STEP_FRAC):
    """Offsets (oe, on) in metres from the frame centre of every side_m square that fits, nearest first.

    Step is at most step_frac x side_m; with no room for two, only the centre crop."""
    def axis(span):
        room = span - side_m
        if room <= 1e-6:
            return [0.0]
        n = int(room / (step_frac * side_m)) + 1
        return [0.0] if n < 2 else [float(v) for v in np.linspace(-room / 2, room / 2, n)]

    offs = [(e, n) for n in axis(frame_h_m) for e in axis(frame_w_m)]
    offs.sort(key=lambda o: math.hypot(*o))
    return offs


def vote(lists, offsets, T, T2, k_out=25, nms_frac=0.5):
    """lists[c]: crop c's hits (dicts with centre_e/centre_n); offsets[c]: crop centre minus frame centre, metres.

    A hit shifted back by its offset is a guess for the frame centre; guesses within T2 / 2 are the same
    place. Each crop adds its best weight 1 / (rank + 5) to a guess, once.
    Returns guesses ranked by vote, NMS-thinned at nms_frac x T.
    """
    pts, crop, wt = [], [], []
    for c, (hits, (oe, on)) in enumerate(zip(lists, offsets)):
        for r, d in enumerate(hits):
            pts.append((d["centre_e"] - oe, d["centre_n"] - on))
            crop.append(c)
            wt.append(1.0 / (r + VOTE_WEIGHT_C))
    if not pts:
        return []
    P, crop, wt = np.array(pts, float), np.array(crop), np.array(wt)
    near = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]) <= T2 / 2
    votes = np.zeros(len(P))
    for c in np.unique(crop):                                         # each crop counts once per guess
        sel = crop == c
        votes += np.where(near[:, sel], wt[sel][None, :], 0).max(1)
    order = np.lexsort((-wt, -votes))
    taken = []
    for o in order:
        if all(math.hypot(*(P[o] - P[t])) > nms_frac * T for t in taken):
            taken.append(o)
            if len(taken) == k_out:
                break
    return [dict(centre_e=float(P[o, 0]), centre_n=float(P[o, 1]), score=float(votes[o]),
                 n_crops=int(len(np.unique(crop[near[o]]))),       # crops backing this guess
                 tile_side=T) for o in taken]
