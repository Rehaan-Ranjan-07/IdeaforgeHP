# low_alt 1.0.0 (2026-12-04). Ported from p1_pipeline (aquibvishesh @ 4f7a57d) code/geoloc/multicrop.py; changed: geoloc -> low_alt in comments only.
"""Sub-squares of the north-up frame, and the vote that turns their hits
into one guess for the frame centre.

Ported from new_pipeline (pipeline_a/exp_altsim.py: `cut` and `vote`).

Why it helps: a wrong place rarely matches several sub-squares of the same
frame in the right relative positions, while the right place collects a
vote from each of them even when the whole-frame search ranked it low.

The grid is the one thing that had to change. In new_pipeline the frame is
the whole camera footprint, much wider than the tile side T, so crops of
the next tile size down (T2 = T / sqrt(2)) sit on a fixed T2 / 2 grid.
Here the frame *is* the centre square: nadir.py returns 320 x 320 covering
the query's footprint, and the retrieval level's footprint T is within
x1.19 of it (the ladder steps by sqrt(2)). A T2 crop then leaves only
(footprint - T2) / 2 of play, and a fixed T2 / 2 step yields nothing but
the centre crop. crop_grid() therefore spreads as many offsets as fit
across the room there is, with a step of at most STEP_FRAC x T2, so the
grid degrades to the single centre crop instead of breaking. Taking T2 two
levels below the query's level (LEVEL_GAP = 2 in q04_vote_cfog.py) is what
makes a real grid on this data.

cv2 is imported inside the functions (see low_alt/__init__.py).
"""
import math

import numpy as np

STEP_FRAC = 0.5          # crop step as a fraction of the crop side (new_pipeline's T2 / 2)
MIN_VALID = 0.9          # a crop is used only if this much of it is surveyed ground
VOTE_WEIGHT_C = 5.0      # a hit at rank r is worth 1 / (r + VOTE_WEIGHT_C)


def cut(base, bg, oe, on, side_e, side_n, out_w, out_h, interp=None, clip=None):
    """North-up crop of ground size side_e x side_n metres, centred (oe, on)
    metres from `base`'s centre, resampled to out_w x out_h pixels.

    base: north-up image, bg metres per pixel. clip: (lo, hi) to clamp the
    bicubic overshoot with, or None to leave the values alone.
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
    """Offsets (oe, on) in metres from the frame centre of every side_m
    square that fits inside a frame_w_m x frame_h_m frame, nearest the
    centre first. The step is at most step_frac x side_m; when the frame
    has no room for two, the centre crop is returned on its own."""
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
    """lists[c]: crop c's retrieval hits, each a dict with centre_e/centre_n
    (a tile centre); offsets[c]: that crop's centre minus the frame centre,
    in metres. Shifting a hit back by the offset turns it into a guess for
    the frame centre; guesses within T2 / 2 of each other are the same
    place. Each crop adds its best weight 1 / (rank + 5) to a guess, once.

    Returns the guesses ranked by vote, thinned at nms_frac x T, best first.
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
                 n_crops=int(len(np.unique(crop[near[o]]))),       # how many crops back this guess
                 tile_side=T) for o in taken]
