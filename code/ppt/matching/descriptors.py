"""Cross-modal dense descriptors to compare against CFOG (thermal photo vs. daylight map), plus a block-vote score.

Every descriptor has the CFOG call signature, so it plugs into localize_dense / match_dense / match_translation /
block_matches through their `feat=` argument:

    f(img, mask=None, n_orient=9, sigma_grad=1.0, sigma_space=2.5) -> (H, W, C) float32,
    L2-normalised per pixel, 0 outside the mask.

  mind  - MIND (Heinrich et al. 2012): for each pixel, Gaussian-weighted patch distance to its neighbours at a set of
          offsets, D_r(x); MIND_r(x) = exp(-D_r(x) / V(x)), V = mean of D over the offsets. Describes the local
          self-similarity layout, not the intensities -> unaffected by thermal contrast reversal.
  lss   - Local self-similarity (Shechtman & Irani 2007): SSD of a small patch with every patch in a disc of radius R,
          turned into a correlation surface exp(-SSD / max(var_noise, var_auto)), max-pooled into log-polar bins.
  pc    - Phase congruency oriented channels (Kovesi PC with log-Gabor filters, HOPC / RIFT idea): per orientation,
          PC_o = max(0, |sum_s E_so| - T) / (sum_s A_so + eps), then spatial pooling like CFOG. Phase-based, so
          insensitive to contrast level and polarity; edges AND lines respond.

The images in the area search are small (flattened frame ~100-400 px at 3-8 m/px), so everything is plain numpy /
OpenCV on the CPU.
"""
from __future__ import annotations

import cv2
import numpy as np


# ----------------------------------------------------------------------------- shared helpers
def _prep(img, mask):
    """Same input as cfog: grey, stretch 1..99% of the valid pixels to 0..1, invalid = median."""
    a = img.astype(np.float32)
    if a.ndim == 3:
        a = a.mean(-1)
    v = a[mask] if mask is not None and mask.any() else a.ravel()
    lo, hi = np.percentile(v, [1, 99]) if v.size else (0.0, 1.0)
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    if mask is not None:
        a = np.where(mask, a, float(np.median(a[mask])) if mask.any() else 0.0).astype(np.float32)
    return a


def _finish(ch, mask, sigma_space=0.0):
    """Optional spatial pooling per channel, per-pixel L2 norm, zero outside the mask."""
    ch = np.ascontiguousarray(ch, np.float32)
    if sigma_space and sigma_space > 0:
        for k in range(ch.shape[-1]):
            ch[..., k] = cv2.GaussianBlur(ch[..., k], (0, 0), sigma_space)
    ch /= np.linalg.norm(ch, axis=-1, keepdims=True) + 1e-6
    if mask is not None:
        ch[~mask] = 0
    return ch


def _shift(a, dy, dx):
    """a shifted so that out[y, x] = a[y + dy, x + dx] (edge-replicated borders)."""
    h, w = a.shape
    p = max(abs(dy), abs(dx))
    if p == 0:
        return a
    ap = cv2.copyMakeBorder(a, p, p, p, p, cv2.BORDER_REPLICATE)
    return ap[p + dy: p + dy + h, p + dx: p + dx + w]


# ----------------------------------------------------------------------------- MIND
# offsets: 4-neighbourhood at distance 1 and 2 + diagonals at 1 -> 12 channels (a "dense" variant of MIND's six-
# neighbourhood, for 2-D)
MIND_OFFSETS = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1),
                (0, 2), (2, 0), (0, -2), (-2, 0)]


def mind(img, mask=None, n_orient=9, sigma_grad=1.0, sigma_space=2.5, sigma_patch=1.0, offsets=None):
    a = _prep(img, mask)
    a = cv2.GaussianBlur(a, (0, 0), max(0.5, 0.5 * sigma_grad))     # light denoise (thermal noise)
    offs = offsets or MIND_OFFSETS
    D = np.stack([cv2.GaussianBlur((a - _shift(a, dy, dx)) ** 2, (0, 0), sigma_patch) for dy, dx in offs], -1)
    V = D.mean(-1, keepdims=True)
    # robust floor on V: flat areas (V ~ 0) would otherwise turn sensor noise into full-contrast descriptors
    vv = V[mask] if mask is not None and mask.any() else V.ravel()
    floor = max(float(np.percentile(vv, 10)), 1e-6) if vv.size else 1e-6
    M = np.exp(-D / np.maximum(V, floor))
    M /= M.max(-1, keepdims=True) + 1e-6
    # MIND is normally compared by SSD; for the normalised correlation used here the constant part carries nothing
    M -= M.mean(-1, keepdims=True)
    return _finish(M, mask, 0.5 * sigma_space)


# ----------------------------------------------------------------------------- LSS
def lss(img, mask=None, n_orient=9, sigma_grad=1.0, sigma_space=2.5, radius=6, patch=3, n_ang=8, n_rad=3,
        var_noise=None):
    a = _prep(img, mask)
    a = cv2.GaussianBlur(a, (0, 0), max(0.5, 0.5 * sigma_grad))
    R = float(radius)
    # sparse log-polar sampling (speed): per bin, 2 sample offsets (two sub-radii x the bin's centre angle) instead of
    # every disc pixel; the bin value is the max over its samples, as in LSS
    offs, bins = [], []
    r_edges = np.exp(np.linspace(np.log(1.0), np.log(R + 0.5), n_rad + 1))
    for rb in range(n_rad):
        for frac_r in (0.3, 0.8):
            r = r_edges[rb] + frac_r * (r_edges[rb + 1] - r_edges[rb])
            for ab in range(n_ang):
                t = -np.pi + (ab + 0.5) * 2 * np.pi / n_ang
                o = (int(round(r * np.sin(t))), int(round(r * np.cos(t))))
                if o == (0, 0):
                    continue
                offs.append(o)
                bins.append(rb * n_ang + ab)
    near_offs = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    k = (patch, patch)
    _ssd = lambda dy, dx: cv2.boxFilter((a - _shift(a, dy, dx)) ** 2, -1, k, normalize=True)  # noqa: E731
    ssd = np.stack([_ssd(dy, dx) for dy, dx in offs], -1)
    # var_auto: largest SSD at radius 1 (the patch's own "texture" level); var_noise: global floor
    var_auto = np.stack([_ssd(dy, dx) for dy, dx in near_offs], -1).max(-1, keepdims=True)
    if var_noise is None:
        vv = var_auto[mask] if mask is not None and mask.any() else var_auto.ravel()
        var_noise = max(float(np.percentile(vv, 20)), 1e-6) if vv.size else 1e-6
    S = np.exp(-ssd / np.maximum(var_auto, var_noise))
    bins = np.asarray(bins)
    out = np.zeros(a.shape + (n_ang * n_rad,), np.float32)
    for b in range(n_ang * n_rad):
        sel = np.nonzero(bins == b)[0]
        if sel.size:
            out[..., b] = S[..., sel].max(-1)
    out -= out.min(-1, keepdims=True)          # LSS normalisation: stretch each descriptor to 0..1
    out /= out.max(-1, keepdims=True) + 1e-6
    out -= out.mean(-1, keepdims=True)
    return _finish(out, mask, 0.5 * sigma_space)


# ----------------------------------------------------------------------------- phase congruency
_PC_CACHE = {}


def _loggabor_bank(h, w, n_orient, n_scale, min_wl, mult, sigma_on_f, d_theta_sigma):
    key = (h, w, n_orient, n_scale, min_wl, mult, sigma_on_f, d_theta_sigma)
    if key in _PC_CACHE:
        return _PC_CACHE[key]
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    rad = np.hypot(fx, fy)
    rad[0, 0] = 1.0
    theta = np.arctan2(-fy, fx)
    lp = 1.0 / (1.0 + (rad / 0.45) ** 30)                        # low-pass to stop wrap-around high frequencies
    radial = []
    for s in range(n_scale):
        f0 = 1.0 / (min_wl * mult ** s)
        g = np.exp(-(np.log(rad / f0)) ** 2 / (2 * np.log(sigma_on_f) ** 2)) * lp
        g[0, 0] = 0.0
        radial.append(g)
    ang = []
    for o in range(n_orient):
        t0 = o * np.pi / n_orient
        # ONE-sided angular window (t0 only, not t0 + pi) -> the filter response is analytic: real = even, imag = odd
        d = np.abs(np.arctan2(np.sin(theta - t0), np.cos(theta - t0)))
        ang.append(np.exp(-d ** 2 / (2 * d_theta_sigma ** 2)))
    _PC_CACHE[key] = (radial, ang)
    return radial, ang


def phase_congruency(img, mask=None, n_orient=6, n_scale=4, min_wl=3.0, mult=2.1, sigma_on_f=0.55, k_noise=2.0,
                     eps=1e-4):
    """Kovesi-style phase congruency per orientation -> (H, W, n_orient) (not normalised)."""
    a = _prep(img, mask)
    h, w = a.shape
    # pad to reduce FFT wrap-around at the borders
    p = int(min_wl * mult ** (n_scale - 1))
    ap = cv2.copyMakeBorder(a, p, p, p, p, cv2.BORDER_REFLECT)
    from scipy import fft as sfft
    H, W = ap.shape
    F = sfft.fft2((ap - ap.mean()).astype(np.complex64), workers=-1)
    radial, ang = _loggabor_bank(H, W, n_orient, n_scale, min_wl, mult, sigma_on_f, np.pi / n_orient / 1.2)
    out = np.zeros((h, w, n_orient), np.float32)
    for o in range(n_orient):
        # all scales of one orientation in one batched inverse FFT
        bank = np.stack([(radial[s] * ang[o] * 2.0).astype(np.float32) for s in range(n_scale)])
        EO = sfft.ifft2(F[None] * bank, axes=(-2, -1), workers=-1)       # analytic: even + i odd
        sumE = np.zeros((H, W), np.complex64)
        sumA = np.zeros((H, W), np.float32)
        tau = None
        for s in range(n_scale):
            eo = EO[s]
            A = np.abs(eo)
            if s == 0:   # noise level from the smallest scale (Rayleigh: median / sqrt(ln 4))
                tau = np.median(A) / np.sqrt(np.log(4))
            sumE += eo
            sumA += A
        # expected total noise energy over the scales (Kovesi): tau * sum of 1/mult^s, plus k_noise spreads
        tot = tau * (1 - (1 / mult) ** n_scale) / (1 - 1 / mult)
        T = tot * np.sqrt(np.pi / 2) + k_noise * tot * np.sqrt((4 - np.pi) / 2)
        pc = np.maximum(np.abs(sumE) - T, 0) / (sumA + eps)
        out[..., o] = pc[p: p + h, p: p + w]
    return out


def pc(img, mask=None, n_orient=9, sigma_grad=1.0, sigma_space=2.5, pc_orient=6):
    """Phase-congruency oriented descriptor ("HOPC-like"): PC per orientation, spatial pooling, smoothing across
    neighbouring orientations, per-pixel L2 norm. n_orient (the CFOG argument) is ignored; pc_orient is used."""
    ch = phase_congruency(img, mask, n_orient=pc_orient)
    for k in range(ch.shape[-1]):
        ch[..., k] = cv2.GaussianBlur(ch[..., k], (0, 0), sigma_space)
    ch = 0.25 * np.roll(ch, 1, -1) + 0.5 * ch + 0.25 * np.roll(ch, -1, -1)
    return _finish(ch, mask, 0.0)


DESCRIPTORS = dict(mind=mind, lss=lss, pc=pc)


# ----------------------------------------------------------------------------- block vote
def block_vote(q, qmask, ref, rmask, best, grid=5, frac=0.4, search_px=None, tol_px=3.0, min_score=0.0, **kw):
    """Block vote for one whole-frame placement `best` (from match_dense: dx, dy, rot, scale, _turned).

    1. Turn the flattened frame like the whole-frame answer; cut it into grid x grid overlapping blocks (`frac` of the
       valid extent each); drop blocks with < 50% valid pixels.
    2. Slide EACH block on its own over the map descriptor within +-search_px of where the whole-frame answer puts it
       (search_px=None -> the whole map window: fully independent votes).
    3. A block votes YES if its own best shift lands within tol_px of the whole-frame shift and its own peak score is
       >= min_score.
    Returns dict(vote = yes / blocks, wvote = sum of yes-block peak scores / sum of all block peak scores,
    n_blocks, n_yes, spread_px = median distance of all block shifts from the whole-frame shift).

    Why it separates look-alikes: a look-alike place matches the frame's overall layout, but its parts disagree
    (each block finds its own best spot somewhere else); at the true place every part lands at the same shift."""
    from .dense import RefFFT, _turn, cfog, match_translation
    feat = kw.get("feat") or cfog
    if "_turned" in best:
        qq, mm, Q = best["_turned"]
    else:
        uav = kw.pop("uav_px", (0, 0))
        qq, mm = _turn(q, qmask, uav, best.get("rot", 0.0), best.get("scale", 1.0))
        Q = feat(qq, mm, kw.get("n_orient", 9), kw.get("sigma_grad", 1.0), kw.get("sigma_space", 2.5))
    Rdesc = kw.get("Rdesc")
    if Rdesc is None:
        Rdesc = feat(ref, rmask, kw.get("n_orient", 9), kw.get("sigma_grad", 1.0), kw.get("sigma_space", 2.5))
    full_fft = kw.get("ref_fft") if search_px is None else None
    if search_px is None and full_fft is None:
        full_fft = RefFFT(Rdesc, rmask)
    ys, xs = np.nonzero(mm)
    if ys.size == 0:
        return dict(vote=np.nan, wvote=np.nan, n_blocks=0, n_yes=0, spread_px=np.nan)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    bh, bw = max(8, int((y1 - y0) * frac)), max(8, int((x1 - x0) * frac))
    cy = np.linspace(y0 + bh / 2, y1 - bh / 2, grid)
    cx = np.linspace(x0 + bw / 2, x1 - bw / 2, grid)
    bx, by = best["dx"], best["dy"]
    yes, n, sc_yes, sc_all, dists = 0, 0, 0.0, 0.0, []
    for yc in cy:
        for xc in cx:
            ya, yb = int(round(yc - bh / 2)), int(round(yc + bh / 2))
            xa, xb = int(round(xc - bw / 2)), int(round(xc + bw / 2))
            sm = np.zeros_like(mm)
            sm[ya:yb, xa:xb] = mm[ya:yb, xa:xb]
            if sm[ya:yb, xa:xb].sum() < 0.5 * bh * bw:
                continue
            if search_px is None:
                # the block as a frame-sized masked template against the whole map window (independent vote)
                r = match_translation(None, sm, None, None, Qdesc=Q, min_overlap=0.5, ref_fft=full_fft)
                if r is None:
                    continue
                dxf, dyf = r["dx"], r["dy"]
            else:
                L = int(search_px)
                ibx, iby = int(round(bx)), int(round(by))
                ry0, rx0 = max(0, iby + ya - L), max(0, ibx + xa - L)
                ry1, rx1 = min(Rdesc.shape[0], iby + yb + L), min(Rdesc.shape[1], ibx + xb + L)
                if ry1 - ry0 < yb - ya or rx1 - rx0 < xb - xa:
                    continue
                r = match_translation(None, sm[ya:yb, xa:xb], None, None, Qdesc=Q[ya:yb, xa:xb], min_overlap=0.5,
                                      ref_fft=RefFFT(Rdesc[ry0:ry1, rx0:rx1], rmask[ry0:ry1, rx0:rx1]))
                if r is None:
                    continue
                dxf, dyf = rx0 + r["dx"] - xa, ry0 + r["dy"] - ya
            n += 1
            d = float(np.hypot(dxf - bx, dyf - by))
            dists.append(d)
            s = max(float(r["score"]), 0.0)
            sc_all += s
            if d <= tol_px and r["score"] >= min_score:
                yes += 1
                sc_yes += s
    if n == 0:
        return dict(vote=np.nan, wvote=np.nan, n_blocks=0, n_yes=0, spread_px=np.nan)
    return dict(vote=yes / n, wvote=sc_yes / max(sc_all, 1e-9), n_blocks=n, n_yes=yes,
                spread_px=float(np.median(dists)))
