"""Dense, modality-robust matching for a (near-)translation search after PPT flattening.

Once a frame is flattened (north-up, metric) and the camera is calibrated, the remaining unknown is
mostly WHERE it sits on the map. Instead of pairing a few distinctive points (which fails on plain
scrubland in heat vs daylight), every pixel gets a small descriptor of its local edge directions and
the whole frame is slid over the map window; the best-scoring shift wins.

Descriptor: CFOG - channel features of oriented gradients (Ye et al., IEEE TGRS 2019), with UNSIGNED
orientations (0-180 deg) so an edge that is dark->bright in one image and bright->dark in the other
(heat vs daylight) still matches. Matching: zero-mean normalised correlation summed over channels,
computed with FFTs. Confidence: how much the best shift beats the best clearly different shift.
numpy + OpenCV + scipy only.
"""
from __future__ import annotations

import cv2
import numpy as np


import os

CFOG_EPS_REL = float(os.environ.get("PPT_CFOG_EPS", "0"))  # 0 = original CFOG (validated default)


def cfog(img, mask=None, n_orient: int = 9, sigma_grad: float = 1.0, sigma_space: float = 2.5):
    """Per-pixel oriented-gradient descriptor, shape (H, W, n_orient), L2-normalised per pixel."""
    a = img.astype(np.float32)
    if a.ndim == 3:
        a = a.mean(-1)
    v = a[mask] if mask is not None and mask.any() else a.ravel()
    lo, hi = np.percentile(v, [1, 99]) if v.size else (0.0, 1.0)
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    if mask is not None:
        a = np.where(mask, a, float(np.median(a[mask])) if mask.any() else 0.0).astype(np.float32)
    a = cv2.GaussianBlur(a, (0, 0), sigma_grad)
    gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    th = np.arange(n_orient) * np.pi / n_orient
    ch = np.stack([np.abs(gx * np.cos(t) + gy * np.sin(t)) for t in th], -1)
    for k in range(n_orient):
        ch[..., k] = cv2.GaussianBlur(ch[..., k], (0, 0), sigma_space)
    ch = 0.25 * np.roll(ch, 1, -1) + 0.5 * ch + 0.25 * np.roll(ch, -1, -1)  # smooth across orientation (wraps)
    nrm = np.linalg.norm(ch, axis=-1, keepdims=True)
    # CFOG_EPS_REL > 0: noise-aware normalisation - flat, noise-only pixels get small vectors instead of unit ones
    eps = CFOG_EPS_REL * float(np.median(nrm[mask])) if (CFOG_EPS_REL > 0 and mask is not None and mask.any()) else         (CFOG_EPS_REL * float(np.median(nrm)) if CFOG_EPS_REL > 0 else 0.0)
    ch /= nrm + eps + 1e-6
    if mask is not None:
        ch[~mask] = 0
    return ch


def fast_len(n: int) -> int:
    """Smallest size >= n made of the factors 2, 3, 5, 7 only. FFTs of awkward sizes (with a large prime factor) were
    1.4-7x slower on the GPU and 3-4x slower on the CPU (measured 2026-11-10); zero-padding to this size gives the same
    correlation values in the part we read out (no wrap-around reaches it)."""
    m = int(n)
    while True:
        k = m
        for p in (2, 3, 5, 7):
            while k % p == 0:
                k //= p
        if k == 1:
            return m
        m += 1


def _xcorr_sum(R, Q):
    """Sum over channels of the 'valid' cross-correlation of R (C, H, W) with Q (C, h, w):
    out[y, x] = sum_c sum_ij R[c, y+i, x+j] Q[c, i, j], shape (H-h+1, W-w+1). One FFT size (H, W) is
    enough (circular wrap-around never reaches the valid part); channels are summed before the inverse."""
    C, H, W = R.shape
    h, w = Q.shape[1:]
    P = (fast_len(H), fast_len(W))         # FFT size (zero-padded; valid part unchanged)
    try:
        from .match import device
        dev = device()
    except Exception:  # torch missing
        dev = "cpu"
    if dev == "cuda":
        import torch
        Rt = torch.from_numpy(np.ascontiguousarray(R, np.float32)).to(dev)
        Qt = torch.from_numpy(np.ascontiguousarray(Q, np.float32)).to(dev)
        F = (torch.fft.rfft2(Rt, s=P) * torch.fft.rfft2(Qt, s=P).conj()).sum(0)
        return torch.fft.irfft2(F, s=P)[: H - h + 1, : W - w + 1].cpu().numpy().astype(np.float64)
    from scipy import fft as sfft
    F = (sfft.rfft2(R, s=P, workers=-1) * np.conj(sfft.rfft2(Q, s=P, workers=-1))).sum(0)
    return sfft.irfft2(F, s=P, workers=-1)[: H - h + 1, : W - w + 1]


def _device():
    try:
        from .match import device
        return device()
    except Exception:  # torch missing
        return "cpu"


class RefFFT:
    """Map-side FFTs (zero-mean features, their energy, the valid mask) computed ONCE per map window and reused
    for every template (all turn tries, the crop-test parts): saves ~2/3 of the FFT work. Same numbers as before."""

    def __init__(self, R, rmask):
        rm = rmask.astype(np.float32)
        self.H, self.W = rm.shape
        self.P = (fast_len(self.H), fast_len(self.W))    # FFT size (zero-padded to 2/3/5/7 factors; same results)
        self.n_r = float(rm.sum())
        self.C = R.shape[-1]
        self.dev = _device()
        if self.n_r < 50:
            self.FR = None
            return
        Rz = (R - R[rmask].mean(0)) * rm[..., None]
        E = (Rz ** 2).sum(-1)
        if self.dev == "cuda":
            import torch
            t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to("cuda")  # noqa: E731
            self.FR = torch.fft.rfft2(t(np.moveaxis(Rz, -1, 0)), s=self.P)
            self.FE = torch.fft.rfft2(t(E), s=self.P)
            self.FM = torch.fft.rfft2(t(rm), s=self.P)
        else:
            from scipy import fft as sfft
            self.FR = sfft.rfft2(np.moveaxis(Rz, -1, 0), s=self.P, workers=-1)
            self.FE = sfft.rfft2(E, s=self.P, workers=-1)
            self.FM = sfft.rfft2(rm, s=self.P, workers=-1)

    def terms(self, Qz, qm):
        """Qz (h, w, C) zero-mean masked template, qm (h, w) mask -> (num, e_r, overlap_count) valid maps."""
        H, W = self.H, self.W
        h, w = qm.shape
        if self.dev == "cuda":
            import torch
            t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to("cuda")  # noqa: E731
            FQ = torch.fft.rfft2(t(np.moveaxis(Qz, -1, 0)), s=self.P)
            Fm = torch.fft.rfft2(t(qm), s=self.P)
            inv = lambda F: torch.fft.irfft2(F, s=self.P)[: H - h + 1, : W - w + 1].cpu().numpy().astype(np.float64)  # noqa: E731
            return inv((self.FR * FQ.conj()).sum(0)), inv(self.FE * Fm.conj()), inv(self.FM * Fm.conj())
        from scipy import fft as sfft
        FQ = sfft.rfft2(np.moveaxis(Qz, -1, 0), s=self.P, workers=-1)
        Fm = sfft.rfft2(qm, s=self.P, workers=-1)
        inv = lambda F: sfft.irfft2(F, s=self.P, workers=-1)[: H - h + 1, : W - w + 1]  # noqa: E731
        return inv((self.FR * np.conj(FQ)).sum(0)), inv(self.FE * np.conj(Fm)), inv(self.FM * np.conj(Fm))


def match_translation(q, qmask, ref, rmask, n_orient=9, sigma_grad=1.0, sigma_space=2.5,
                      min_overlap: float = 0.85, exclude_px: int = 10, Rdesc=None, ref_blur: float = 0.0,
                      Qdesc=None, feat=None, ref_fft=None):
    """Slide the flattened frame q over the map window ref.

    Returns dict(dx, dy, score, ratio, score_map): q pixel (x, y) corresponds to ref pixel (x+dx, y+dy).
    score = zero-mean normalised correlation (sum over channels) at the best shift (-1..1);
    ratio = best score / best score at least exclude_px away (>1 means a clear, unique peak).
    Rdesc: precomputed cfog(ref, rmask) (reuse across rotations / scales); Qdesc: precomputed cfog(q, ...)
    (qmask may then be a sub-part of the mask it was computed with)."""
    feat = feat or cfog  # feature function (ppt.area.features = same features on the GPU)
    Q = feat(q, qmask, n_orient, sigma_grad, sigma_space) if Qdesc is None else Qdesc * qmask[..., None]
    if ref_fft is None:  # map-side FFTs (pass ref_fft to reuse them across templates)
        R = feat(ref, rmask, n_orient, float(np.hypot(sigma_grad, ref_blur)), sigma_space) if Rdesc is None else Rdesc
        ref_fft = RefFFT(R, rmask)
    qm = qmask.astype(np.float32)
    n_q = qm.sum()
    if n_q < 50 or ref_fft.FR is None or ref_fft.H < Q.shape[0] or ref_fft.W < Q.shape[1]:
        return None  # nothing to match (e.g. the window is off the map)
    if ref_fft.dev == "cuda":   # whole search on the GPU, only the small score map + a few numbers come back
        return _match_on_gpu(Q, qm, float(n_q), ref_fft, min_overlap, exclude_px)
    Qz = (Q - Q[qmask].mean(0)) * qm[..., None]       # zero-mean template (inside its mask)
    num, e_r, ov = ref_fft.terms(Qz, qm)               # e_r = map energy under the template footprint
    e_q = float((Qz ** 2).sum())
    overlap = ov / n_q
    score = num / np.sqrt(np.maximum(e_q * e_r, 1e-9))
    score[overlap < min_overlap] = -1.0
    iy, ix = np.unravel_index(int(np.argmax(score)), score.shape)
    best = float(score[iy, ix])
    s2 = score.copy()
    s2[max(0, iy - exclude_px): iy + exclude_px + 1, max(0, ix - exclude_px): ix + exclude_px + 1] = -1.0
    second = float(s2.max())
    # sub-pixel refinement (parabola through the peak and its neighbours)
    dx, dy = float(ix), float(iy)
    if 0 < ix < score.shape[1] - 1:
        l, c, r = score[iy, ix - 1], score[iy, ix], score[iy, ix + 1]
        den = l - 2 * c + r
        dx += 0.5 * (l - r) / den if abs(den) > 1e-9 else 0.0
    if 0 < iy < score.shape[0] - 1:
        u, c, d = score[iy - 1, ix], score[iy, ix], score[iy + 1, ix]
        den = u - 2 * c + d
        dy += 0.5 * (u - d) / den if abs(den) > 1e-9 else 0.0
    return dict(dx=dx, dy=dy, score=best, second=second, ratio=best / max(second, 1e-6), score_map=score)


def _match_on_gpu(Q, qm, n_q, ref_fft, min_overlap, exclude_px):
    """GPU twin of the CPU part of match_translation (same maths): before, every template went to the GPU for the
    FFTs and three valid-size maps came back to be divided / masked / searched in float64 numpy - that traffic and the
    CPU work were most of the time (profile 2026-11-09: FFTs 0.6 s of 39 s). Scores are float32 here (float64 on the
    CPU path): differences ~1e-6, peak positions the same."""
    import torch
    H, W = ref_fft.H, ref_fft.W
    h, w = qm.shape
    Qt = torch.as_tensor(np.ascontiguousarray(Q, np.float32), device="cuda")          # (h, w, C)
    mt = torch.as_tensor(np.ascontiguousarray(qm, np.float32), device="cuda")
    mean = (Qt * mt[..., None]).sum((0, 1)) / n_q
    Qz = (Qt - mean) * mt[..., None]
    e_q = (Qz * Qz).sum()
    P = ref_fft.P
    FQ = torch.fft.rfft2(Qz.permute(2, 0, 1), s=P)
    Fm = torch.fft.rfft2(mt, s=P)
    inv = lambda F: torch.fft.irfft2(F, s=P)[: H - h + 1, : W - w + 1]  # noqa: E731
    num = inv((ref_fft.FR * FQ.conj()).sum(0))
    e_r = inv(ref_fft.FE * Fm.conj())
    ov = inv(ref_fft.FM * Fm.conj())
    score = num / torch.sqrt(torch.clamp(e_q * e_r, min=1e-9))
    score = torch.where(ov / n_q < min_overlap, torch.full_like(score, -1.0), score)
    k = int(torch.argmax(score))
    iy, ix = divmod(k, score.shape[1])
    s2 = score.clone()
    s2[max(0, iy - exclude_px): iy + exclude_px + 1, max(0, ix - exclude_px): ix + exclude_px + 1] = -1.0
    sm = score.double().cpu().numpy()                     # small (search window) map: one transfer
    best, second = float(sm[iy, ix]), float(s2.max())
    dx, dy = float(ix), float(iy)
    if 0 < ix < sm.shape[1] - 1:
        l, c, r = sm[iy, ix - 1], sm[iy, ix], sm[iy, ix + 1]
        den = l - 2 * c + r
        dx += 0.5 * (l - r) / den if abs(den) > 1e-9 else 0.0
    if 0 < iy < sm.shape[0] - 1:
        u, c, d = sm[iy - 1, ix], sm[iy, ix], sm[iy + 1, ix]
        den = u - 2 * c + d
        dy += 0.5 * (u - d) / den if abs(den) > 1e-9 else 0.0
    return dict(dx=dx, dy=dy, score=best, second=second, ratio=best / max(second, 1e-6), score_map=sm)


def _turn(q, qmask, uav_px, rot, sc):
    """Rotate (deg) / scale the flattened frame about its drone pixel (identity: returned unchanged)."""
    if rot == 0.0 and sc == 1.0:
        return q, qmask
    h, w = q.shape[:2]
    A = cv2.getRotationMatrix2D((float(uav_px[0]), float(uav_px[1])), rot, sc)
    qq = cv2.warpAffine(q.astype(np.float32), A, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    mm = cv2.warpAffine(qmask.astype(np.uint8), A, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    return qq, mm


def _c2f_order(rotations, scales, score_of, nominal_scale_only: bool = False):
    """Coarse-to-fine walk over the (turn, scale) grid: every 2nd turn and every 2nd scale (counted from the ones
    nearest 0 deg / 1.0) first, then climb to the best of the 8 grid neighbours until none is better.
    nominal_scale_only: the first pass uses only the scale nearest 1.0 (every 2nd turn); the climb then walks the scale list up or
    down toward the better score ("climb" mode: a wide scale list without trying every scale of the first pass).
    score_of(i, j) runs one try (cached by the caller). Offline replay of 2,200 dev frames' full-grid logs: same
    winning try 98.6-100% (the rest: near-ties on weak frames) with ~40-60% of the tries - more saved on bigger grids
    (that replay was for the default mode, not for nominal_scale_only)."""
    nr, ns = len(rotations), len(scales)
    r0 = int(np.argmin(np.abs(np.asarray(rotations, float))))
    s0 = int(np.argmin(np.abs(np.asarray(scales, float) - 1.0)))
    coarse = [(i, j) for i in range(nr) if (i - r0) % 2 == 0 for j in range(ns)
              if (j == s0 if nominal_scale_only else (j - s0) % 2 == 0)]
    best, bs = None, -np.inf
    for c in coarse:
        s = score_of(*c)
        if s > bs:
            best, bs = c, s
    if best is None:
        return
    while True:
        nb = [(best[0] + a, best[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1)
              if (a or b) and 0 <= best[0] + a < nr and 0 <= best[1] + b < ns]
        moved = False
        for c in nb:
            s = score_of(*c)
            if s > bs:
                best, bs, moved = c, s, True
        if not moved:
            return


def match_dense(q, qmask, ref, rmask, uav_px, rotations=(0.0,), scales=(1.0,), search: str = "grid", **kw):
    """Try a few small rotations/scales of the flattened frame about its drone pixel; keep the best.
    search: "grid" = every (turn, scale) pair; "c2f" = coarse-to-fine walk over the same grid (_c2f_order; for wide
    turn ranges / many scales, e.g. on the Jetson); "climb" = the same walk, but the first pass tries only the scale nearest
    1.0 and the climb then moves up or down the scale list. Returns dict(ref_px of the drone, score, ratio, rot, scale) or None."""
    best = None
    if not np.any(rmask) or not np.any(qmask):
        return None
    deadline = kw.pop("deadline", None)    # perf_counter() time: stop trying further turns / scales after it
    import time as _time
    # map descriptor once; ref_blur softens the (sharper) map to the heat camera's sharpness first
    # NOT kw.setdefault(..., f()): setdefault evaluates f() even when the caller passed the value (wasted work)
    if "Rdesc" not in kw:
        kw["Rdesc"] = (kw.get("feat") or cfog)(ref, rmask, kw.get("n_orient", 9),
                                               float(np.hypot(kw.get("sigma_grad", 1.0), kw.get("ref_blur", 0.0))),
                                               kw.get("sigma_space", 2.5))
    if "ref_fft" not in kw:
        kw["ref_fft"] = RefFFT(kw["Rdesc"], rmask)
    tries = []  # (rot, scale, score, drone x, drone y in ref px) of every try: lets callers see look-alikes elsewhere
    u = np.asarray(uav_px, float)

    feat = kw.get("feat") or cfog

    def one(rot, sc):
        nonlocal best
        if deadline is not None and best is not None and _time.perf_counter() > deadline:
            return -np.inf                 # out of time: keep the best try so far
        qq, mm = _turn(q, qmask, uav_px, rot, sc)
        Q = feat(qq, mm, kw.get("n_orient", 9), kw.get("sigma_grad", 1.0), kw.get("sigma_space", 2.5))
        m = match_translation(qq, mm, ref, rmask, **dict(kw, Qdesc=Q))
        if m is None:
            return -np.inf
        tries.append((rot, sc, m["score"], u[0] + m["dx"], u[1] + m["dy"]))
        if best is None or m["score"] > best["score"]:
            # keep the winning try's turned frame + its features: the crop test / block matches reuse them
            best = dict(m, rot=rot, scale=sc, uav_ref_px=u + np.array([m["dx"], m["dy"]]), _turned=(qq, mm, Q))
        return m["score"]

    if search in ("c2f", "climb") and len(rotations) * len(scales) > 4:
        rots, scs = sorted(float(r) for r in rotations), sorted(float(s) for s in scales)
        cache = {}
        _c2f_order(rots, scs, lambda i, j: cache[(i, j)] if (i, j) in cache else
                   cache.setdefault((i, j), one(rots[i], scs[j])), nominal_scale_only=(search == "climb"))
    elif search in ("grid", "c2f", "climb"):
        for rot in rotations:
            for sc in scales:
                one(rot, sc)
    else:
        raise ValueError(f"search must be 'grid', 'c2f' or 'climb', not {search!r}")
    if best is not None:
        best["tries"] = tries
    return best


def crop_consistency(q, qmask, ref, rmask, uav_px, best, frac: float = 0.6, **kw):
    """Crop test: match 4 overlapping parts of the frame (left / right / top / bottom `frac` of it) on
    their own and measure how far their drone positions land from the whole-frame answer `best`
    (from match_dense; its rotation/scale is applied first). A true match puts all parts in the same place; a lucky
    peak in plain terrain scatters them. Returns (max_spread_px, median_spread_px)."""
    kw = dict(kw)
    kw.pop("Qdesc", None)
    if "_turned" in best:          # the winning try's turned frame + features from match_dense (same numbers)
        q, qmask, Q = best["_turned"]
    else:
        q, qmask = _turn(q, qmask, uav_px, best.get("rot", 0.0), best.get("scale", 1.0))  # same turn as the answer
        Q = None
    # NOT kw.setdefault(..., f()): setdefault evaluates f() even when the caller passed the value (wasted work)
    if "Rdesc" not in kw:
        kw["Rdesc"] = (kw.get("feat") or cfog)(ref, rmask, kw.get("n_orient", 9),
                                               float(np.hypot(kw.get("sigma_grad", 1.0), kw.get("ref_blur", 0.0))),
                                               kw.get("sigma_space", 2.5))
    if "ref_fft" not in kw:
        kw["ref_fft"] = RefFFT(kw["Rdesc"], rmask)
    if Q is None:
        Q = (kw.get("feat") or cfog)(q, qmask, kw.get("n_orient", 9), kw.get("sigma_grad", 1.0), kw.get("sigma_space", 2.5))
    ys, xs = np.nonzero(qmask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    hh, ww = int((y1 - y0) * frac), int((x1 - x0) * frac)
    parts = [(slice(y0, y1), slice(x0, x0 + ww)), (slice(y0, y1), slice(x1 - ww, x1)),
             (slice(y0, y0 + hh), slice(x0, x1)), (slice(y1 - hh, y1), slice(x0, x1))]
    d = []
    for sy, sx in parts:
        m = np.zeros_like(qmask)
        m[sy, sx] = qmask[sy, sx]
        r = match_translation(q, m, ref, rmask, Qdesc=Q, min_overlap=0.5, **kw)
        if r is None:
            d.append(np.inf)
            continue
        d.append(float(np.hypot(r["dx"] - best["dx"], r["dy"] - best["dy"])))
    d = np.array(d)
    return float(d.max()), float(np.median(d))


def block_agreement(q, qmask, ref, rmask, uav_px, best, tol_px: float, grid: int = 5, margin_frac: float = 1.0, window: str = "local", detail: bool = False, **kw):
    """Block-binomial evidence of a whole-frame answer (the idea of the cfog-cascade verification, written for this pipeline).
    The (turned) frame is cut into grid x grid NON-overlapping blocks. Every block is matched on its own in a window of +- margin_frac x its side
    around where the whole-frame answer puts it (window="local"), or over the WHOLE map window of the check (window="wide": no block-window choice, and
    a chance agreement has to beat every other spot of that window). A block AGREES if its own best placement lands within tol_px of the whole-frame shift.
    If the place is wrong, a block's best placement is about uniform over its A placements, so it agrees with probability
    p0 = pi tol^2 / A, and k of n blocks agreeing by luck has probability P = BinomialTail(k; n, p0).
    -> dict(n_use, n_agree, A, p0, sig = -log10 P).
    detail=True: also detail = [(px, py, sx, sy, agree, score)] per used block: its centre relative to the drone pixel (turned-frame pixels), the shift of the
    WHOLE frame that this block alone implies (its own best placement minus its corner), whether it agreed, its match score; best_shift = the whole-frame (dx, dy)."""
    from scipy.stats import binom
    kw = dict(kw)
    kw.pop("Qdesc", None)
    feat = kw.get("feat") or cfog
    if "_turned" in best:
        qq, mm, Q = best["_turned"]
    else:
        qq, mm = _turn(q, qmask, uav_px, best.get("rot", 0.0), best.get("scale", 1.0))
        Q = None
    R = kw.get("Rdesc")
    if R is None:
        R = feat(ref, rmask, kw.get("n_orient", 9), float(np.hypot(kw.get("sigma_grad", 1.0), kw.get("ref_blur", 0.0))), kw.get("sigma_space", 2.5))
    if Q is None:
        Q = feat(qq, mm, kw.get("n_orient", 9), kw.get("sigma_grad", 1.0), kw.get("sigma_space", 2.5))
    ys, xs = np.nonzero(mm)
    out = dict(n_use=0, n_agree=0, A=0.0, p0=1.0, sig=0.0)
    if ys.size == 0:
        return out
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    wide = (window == "wide")
    rf = RefFFT(R, rmask) if wide else None                    # wide: the map window's features are transformed once for all blocks
    ey = np.linspace(y0, y1, grid + 1).round().astype(int)
    ex = np.linspace(x0, x1, grid + 1).round().astype(int)
    bx, by = int(round(best["dx"])), int(round(best["dy"]))
    n_use, n_ag, areas = 0, 0, []
    det = []
    u0, u1 = float(uav_px[0]), float(uav_px[1])
    for a in range(grid):
        for b in range(grid):
            ya, yb, xa, xb = ey[a], ey[a + 1], ex[b], ex[b + 1]
            sm = mm[ya:yb, xa:xb]
            if sm.size == 0 or sm.sum() < 0.5 * sm.size:
                continue
            if wide:
                r = match_translation(None, sm, None, None, Qdesc=Q[ya:yb, xa:xb], min_overlap=0.5, ref_fft=rf)
                if r is None:
                    continue
                n_use += 1
                areas.append(float((R.shape[0] - (yb - ya) + 1) * (R.shape[1] - (xb - xa) + 1)))
                agr = bool(np.hypot(r["dx"] - xa - best["dx"], r["dy"] - ya - best["dy"]) <= tol_px)
                n_ag += int(agr)
                if detail:
                    det.append((0.5 * (xa + xb) - u0, 0.5 * (ya + yb) - u1, float(r["dx"] - xa), float(r["dy"] - ya), agr, float(r.get("score", np.nan))))
                continue
            L = int(round(margin_frac * max(yb - ya, xb - xa)))
            ry0, rx0 = max(0, by + ya - L), max(0, bx + xa - L)
            ry1, rx1 = min(R.shape[0], by + yb + L), min(R.shape[1], bx + xb + L)
            if ry1 - ry0 < yb - ya or rx1 - rx0 < xb - xa:
                continue
            r = match_translation(None, sm, None, None, Qdesc=Q[ya:yb, xa:xb], min_overlap=0.5,
                                  ref_fft=RefFFT(R[ry0:ry1, rx0:rx1], rmask[ry0:ry1, rx0:rx1]))
            if r is None:
                continue
            n_use += 1
            areas.append(float((ry1 - ry0 - (yb - ya) + 1) * (rx1 - rx0 - (xb - xa) + 1)))      # placements the block had
            agr = bool(np.hypot(rx0 + r["dx"] - xa - best["dx"], ry0 + r["dy"] - ya - best["dy"]) <= tol_px)
            n_ag += int(agr)
            if detail:
                det.append((0.5 * (xa + xb) - u0, 0.5 * (ya + yb) - u1, float(rx0 + r["dx"] - xa), float(ry0 + r["dy"] - ya), agr, float(r.get("score", np.nan))))
    if not n_use:
        return out
    A = float(np.mean(areas))
    p0 = min(1.0, np.pi * tol_px ** 2 / max(A, 1.0))
    sig = float(-binom.logsf(n_ag - 1, n_use, p0) / np.log(10.0)) if n_ag > 0 else 0.0
    res = dict(n_use=n_use, n_agree=n_ag, A=A, p0=float(p0), sig=max(sig, 0.0))
    if detail:
        res.update(detail=det, best_shift=(float(best["dx"]), float(best["dy"])))
    return res


def block_matches(q, qmask, ref, rmask, uav_px, best, grid: int = 6, frac: float = 0.35, tol_px: float = 5.0,
                  local_px: int | None = None, **kw):
    """Matched spots from the whole-picture answer: cut the (turned) flattened frame into a grid x grid lattice of
    overlapping blocks (`frac` of the frame each), slide every block on its own, keep blocks that land within
    tol_px of the whole-frame shift. Returns (flat_px, ref_px): block centres in the UNTURNED flattened frame and
    the matching map-window pixels -> input for pose (tilt + position) refinement.
    local_px (speed, 2026-11-09): search every block only within +-local_px of the whole-frame shift (one small map crop
    + its FFTs shared by all blocks) instead of the whole window - a block is kept only if it lands within tol_px of
    that shift anyway; None = whole window (old behaviour). A block whose best lies outside the crop can now be kept at
    its local best: more blocks for the tilt fit, which is still gated by its fit gain and maximum tilt change.
    ONLY for the tilt refinement - never for the 5 km block-agreement check (ppt.area block_check counts blocks that land
    on a candidate; a local search would hand look-alikes chance agreements)."""
    rot, sc = best.get("rot", 0.0), best.get("scale", 1.0)
    kw = dict(kw)
    kw.pop("Qdesc", None)
    feat = kw.get("feat") or cfog
    if "_turned" in best:          # reuse the winning try's turned frame + features (same numbers)
        qq, mm, Q0 = best["_turned"]
    else:
        qq, mm = _turn(q, qmask, uav_px, rot, sc)
        Q0 = None
    if "Rdesc" not in kw:          # (not setdefault: it would compute the features even when passed)
        kw["Rdesc"] = feat(ref, rmask, kw.get("n_orient", 9),
                           float(np.hypot(kw.get("sigma_grad", 1.0), kw.get("ref_blur", 0.0))), kw.get("sigma_space", 2.5))
    if "ref_fft" not in kw:
        kw["ref_fft"] = RefFFT(kw["Rdesc"], rmask)
    Q = Q0 if Q0 is not None else feat(qq, mm, kw.get("n_orient", 9), kw.get("sigma_grad", 1.0), kw.get("sigma_space", 2.5))
    ys, xs = np.nonzero(mm)
    if ys.size == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    bh, bw = max(8, int((y1 - y0) * frac)), max(8, int((x1 - x0) * frac))
    cy = np.linspace(y0 + bh / 2, y1 - bh / 2, grid)
    cx = np.linspace(x0 + bw / 2, x1 - bw / 2, grid)
    A = cv2.getRotationMatrix2D((float(uav_px[0]), float(uav_px[1])), rot, sc)
    Ainv = cv2.invertAffineTransform(A)
    if local_px is not None:
        # each BLOCK alone (its own pixels, not a frame-sized masked template) against the small map patch that holds
        # its placements within +-local_px of where the whole-frame answer puts it -> FFTs ~6x smaller than before
        L = int(local_px)
        bx, by = int(round(best["dx"])), int(round(best["dy"]))
        R = kw["Rdesc"]
        flat, refp = [], []
        for yc in cy:
            for xc in cx:
                ya, yb = int(round(yc - bh / 2)), int(round(yc + bh / 2))
                xa, xb = int(round(xc - bw / 2)), int(round(xc + bw / 2))
                sm = mm[ya:yb, xa:xb]
                if sm.sum() < 0.5 * bh * bw:
                    continue
                ry0, rx0 = max(0, by + ya - L), max(0, bx + xa - L)
                ry1, rx1 = min(R.shape[0], by + yb + L), min(R.shape[1], bx + xb + L)
                if ry1 - ry0 < yb - ya or rx1 - rx0 < xb - xa:
                    continue
                r = match_translation(None, sm, None, None, Qdesc=Q[ya:yb, xa:xb], min_overlap=0.5,
                                      ref_fft=RefFFT(R[ry0:ry1, rx0:rx1], rmask[ry0:ry1, rx0:rx1]))
                if r is None:
                    continue
                dxf, dyf = rx0 + r["dx"] - xa, ry0 + r["dy"] - ya          # the equivalent whole-frame shift
                if np.hypot(dxf - best["dx"], dyf - best["dy"]) > tol_px:
                    continue
                yy, xx = np.nonzero(sm)
                c = np.array([xx.mean() + xa, yy.mean() + ya])              # block centre (turned frame)
                flat.append(Ainv[:, :2] @ c + Ainv[:, 2])
                refp.append(c + np.array([dxf, dyf]))
        return np.array(flat).reshape(-1, 2), np.array(refp).reshape(-1, 2)
    flat, refp = [], []
    for yc in cy:
        for xc in cx:
            m = np.zeros_like(mm)
            ya, yb = int(round(yc - bh / 2)), int(round(yc + bh / 2))
            xa, xb = int(round(xc - bw / 2)), int(round(xc + bw / 2))
            m[ya:yb, xa:xb] = mm[ya:yb, xa:xb]
            if m.sum() < 0.5 * bh * bw:
                continue
            r = match_translation(qq, m, ref, rmask, Qdesc=Q, min_overlap=0.5,
                                  **{k: v for k, v in kw.items() if k in ("ref_fft", "feat", "n_orient", "sigma_grad", "sigma_space")})
            if r is None or np.hypot(r["dx"] - best["dx"], r["dy"] - best["dy"]) > tol_px:
                continue
            yy, xx = np.nonzero(m)
            c = np.array([xx.mean(), yy.mean()])                       # block centre (turned frame)
            flat.append(Ainv[:, :2] @ c + Ainv[:, 2])                 # -> unturned flattened frame
            refp.append(c + np.array([r["dx"], r["dy"]]))
    return np.array(flat).reshape(-1, 2), np.array(refp).reshape(-1, 2)
