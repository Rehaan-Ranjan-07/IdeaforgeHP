"""Compute CFOG features and run dense whole-image matching for a translation search on a flattened frame.

Every pixel gets a descriptor of its local edge directions and the whole frame is slid over the map window; the best
score wins. This works where point matchers fail, for example on plain scrub or thermal against daylight imagery.

Descriptor: CFOG, channel features of oriented gradients (Ye et al., IEEE TGRS 2019), with unsigned orientations
(0-180 deg) so that contrast-reversed edges still match. Matching: zero-mean normalised correlation summed over channels,
via FFT.

Edge kernel: Sobel 3x3 by default; ksize 5 is separable [-1,-2,0,2,1]/8 x [1,4,6,4,1]/16. The GPU path (area.cfog_torch)
reads the same setting so that the photo, map, coarse and precise steps agree.
"""
from __future__ import annotations

import cv2
import numpy as np

EDGE_DEFAULT = dict(ksize=3)      # sobel3; 5 = sobel5
EDGE = dict(EDGE_DEFAULT)


def set_edge(ksize=None) -> dict:
    """Set the CFOG derivative kernel module-wide (3 or 5; None keeps it) and return the setting."""
    new = dict(EDGE)
    if ksize is not None:
        new["ksize"] = int(ksize)
    if new["ksize"] not in (3, 5):
        raise ValueError(f"edge ksize must be 3 or 5: {new['ksize']}")
    EDGE.clear()
    EDGE.update(new)
    return dict(EDGE)


def reset_edge() -> dict:
    """Restore the default kernel (Sobel 3x3) and return the setting."""
    EDGE.clear()
    EDGE.update(EDGE_DEFAULT)
    return dict(EDGE)


def edge_tag(cfg=None) -> str:
    """Return the kernel tag, 'sobel3' or 'sobel5'."""
    c = EDGE if cfg is None else cfg
    return f"sobel{int(c['ksize'])}"


def edge_support_px(sigma_grad: float = 1.0, sigma_space: float = 2.5) -> int:
    """Return how far (px) one output pixel of cfog looks, for the tile padding of the pooled map features."""
    return int(np.ceil(4 * sigma_grad + 4 * sigma_space + EDGE["ksize"] // 2 + 1))


def deriv_kernels(ksize: int):
    """Return normalised separable derivative kernels ((kx, ky) for d/dx, (kx, ky) for d/dy), as cv2.sepFilter2D takes them."""
    dx = cv2.getDerivKernels(1, 0, ksize, normalize=True)
    dy = cv2.getDerivKernels(0, 1, ksize, normalize=True)
    return ((dx[0].ravel().astype(np.float32), dx[1].ravel().astype(np.float32)),
            (dy[0].ravel().astype(np.float32), dy[1].ravel().astype(np.float32)))


def _orient_channels(a, sigma, n_orient, ksize):
    """Return |gradient . direction| for n_orient unsigned directions after a Gaussian pre-blur, (H, W, n_orient)."""
    b = cv2.GaussianBlur(a, (0, 0), sigma)
    if ksize == 3:
        gx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    else:
        (xk, yk), (xk2, yk2) = deriv_kernels(ksize)
        gx = cv2.sepFilter2D(b, cv2.CV_32F, xk, yk)
        gy = cv2.sepFilter2D(b, cv2.CV_32F, xk2, yk2)
    th = np.arange(n_orient) * np.pi / n_orient
    return np.stack([np.abs(gx * np.cos(t) + gy * np.sin(t)) for t in th], -1)


def cfog(img, mask=None, n_orient: int = 9, sigma_grad: float = 1.0, sigma_space: float = 2.5):
    """Return the per-pixel oriented-gradient descriptor (H, W, n_orient), L2-normalised per pixel.

    Steps: 1 stretch the valid pixels' 1st..99th percentile to 0..1 (invalid = median); 2 Gaussian pre-blur sigma_grad;
    3 gradient (EDGE ksize); 4 n_orient unsigned direction channels; 5 Gaussian pooling sigma_space; 6 smoothing across
    neighbouring directions 0.25/0.5/0.25; 7 per-pixel L2 norm; 8 invalid pixels = 0.
    """
    a = img.astype(np.float32)
    if a.ndim == 3:
        a = a.mean(-1)
    v = a[mask] if mask is not None and mask.any() else a.ravel()
    lo, hi = np.percentile(v, [1, 99]) if v.size else (0.0, 1.0)
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    if mask is not None:
        a = np.where(mask, a, float(np.median(a[mask])) if mask.any() else 0.0).astype(np.float32)
    ch = _orient_channels(a, sigma_grad, n_orient, EDGE["ksize"])
    for k in range(n_orient):
        ch[..., k] = cv2.GaussianBlur(ch[..., k], (0, 0), sigma_space)
    ch = 0.25 * np.roll(ch, 1, -1) + 0.5 * ch + 0.25 * np.roll(ch, -1, -1)  # smooth across orientations (circular)
    nrm = np.linalg.norm(ch, axis=-1, keepdims=True)
    ch /= nrm + 1e-6
    if mask is not None:
        ch[~mask] = 0
    return ch


def fast_len(n: int) -> int:
    """Return the smallest size >= n made only of the factors 2, 3, 5 and 7.

    Other FFT sizes were 1.4-7x slower on the GPU and 3-4x slower on the CPU; zero-padding to this size leaves the
    read-out correlation values unchanged (no wrap-around reaches them).
    """
    m = int(n)
    while True:
        k = m
        for p in (2, 3, 5, 7):
            while k % p == 0:
                k //= p
        if k == 1:
            return m
        m += 1


def _device():
    """Return the compute device, or 'cpu' when torch is not available."""
    try:
        from high_alt.common.device import device
        return device()
    except Exception:  # torch not installed
        return "cpu"


class RefFFT:
    """Hold the map-side FFTs (zero-mean features, energy, valid mask), computed once per map window, for every template."""

    def __init__(self, R, rmask):
        rm = rmask.astype(np.float32)
        self.H, self.W = rm.shape
        self.P = (fast_len(self.H), fast_len(self.W))    # FFT size, zero-padded to 2/3/5/7 factors (same results)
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
        """Return the valid-shift maps (num, e_r, overlap_count) for a zero-mean masked template Qz (h, w, C), mask qm (h, w)."""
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
    """Slide the flattened frame q over the map window ref and return the best shift, or None.

    Returns dict(dx, dy, score, second, ratio, score_map): q pixel (x, y) maps to ref pixel (x+dx, y+dy).
    score = zero-mean normalised correlation at the best shift (-1..1);
    ratio = best score / best score at least exclude_px away (> 1: a clear, unique peak).
    Rdesc / Qdesc: precomputed cfog of ref / q (qmask may be a sub-part of the mask that Qdesc used).
    """
    feat = feat or cfog
    Q = feat(q, qmask, n_orient, sigma_grad, sigma_space) if Qdesc is None else Qdesc * qmask[..., None]
    if ref_fft is None:
        R = feat(ref, rmask, n_orient, float(np.hypot(sigma_grad, ref_blur)), sigma_space) if Rdesc is None else Rdesc
        ref_fft = RefFFT(R, rmask)
    qm = qmask.astype(np.float32)
    n_q = qm.sum()
    if n_q < 50 or ref_fft.FR is None or ref_fft.H < Q.shape[0] or ref_fft.W < Q.shape[1]:
        return None  # window outside the map
    if ref_fft.dev == "cuda":
        return _match_on_gpu(Q, qm, float(n_q), ref_fft, min_overlap, exclude_px)
    Qz = (Q - Q[qmask].mean(0)) * qm[..., None]  # zero-mean inside the mask
    num, e_r, ov = ref_fft.terms(Qz, qm)  # e_r: map energy under the template
    e_q = float((Qz ** 2).sum())
    overlap = ov / n_q
    score = num / np.sqrt(np.maximum(e_q * e_r, 1e-9))
    score[overlap < min_overlap] = -1.0
    iy, ix = np.unravel_index(int(np.argmax(score)), score.shape)
    best = float(score[iy, ix])
    s2 = score.copy()
    s2[max(0, iy - exclude_px): iy + exclude_px + 1, max(0, ix - exclude_px): ix + exclude_px + 1] = -1.0
    second = float(s2.max())
    # Sub-pixel refinement: a parabola through the peak and its neighbours.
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
    """Run the CPU part of match_translation on the GPU; only the small score map and a few numbers return to the host.

    Scores are float32 (float64 on the CPU): differences ~1e-6, same peak positions.
    """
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
    sm = score.double().cpu().numpy()                     # small map (search window only): one transfer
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
    """Rotate (deg) and scale the flattened frame about its drone pixel; the identity returns it unchanged."""
    if rot == 0.0 and sc == 1.0:
        return q, qmask
    h, w = q.shape[:2]
    A = cv2.getRotationMatrix2D((float(uav_px[0]), float(uav_px[1])), rot, sc)
    from high_alt.common import fast as _fast
    if _fast.ON.get("gpu_warp") and _device() == "cuda":
        return _turn_gpu(q, qmask, A)
    qq = cv2.warpAffine(q.astype(np.float32), A, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    mm = cv2.warpAffine(qmask.astype(np.uint8), A, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    return qq, mm


def _turn_gpu(q, qmask, A):
    """Run _turn on the GPU: destination pixel (x, y) reads the source at A^-1 (x, y) (pixel centres, like cv2.warpAffine).

    Bilinear for the image, nearest for the mask, zero outside the frame.
    """
    import torch
    import torch.nn.functional as F
    h, w = q.shape[:2]
    Ai = cv2.invertAffineTransform(A).astype(np.float64)
    ys, xs = torch.meshgrid(torch.arange(h, device="cuda", dtype=torch.float64),
                            torch.arange(w, device="cuda", dtype=torch.float64), indexing="ij")
    At = torch.as_tensor(Ai, device="cuda")
    sx = At[0, 0] * xs + At[0, 1] * ys + At[0, 2]
    sy = At[1, 0] * xs + At[1, 1] * ys + At[1, 2]
    grid = torch.stack([2.0 * sx / max(w - 1, 1) - 1.0, 2.0 * sy / max(h - 1, 1) - 1.0], -1)[None].float()
    a = torch.as_tensor(np.ascontiguousarray(q, np.float32), device="cuda")
    a = a[None, None] if a.ndim == 2 else a.permute(2, 0, 1)[None]
    qq = F.grid_sample(a, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0]
    qq = (qq[0] if q.ndim == 2 else qq.permute(1, 2, 0)).cpu().numpy()
    m = torch.as_tensor(np.ascontiguousarray(qmask, np.float32), device="cuda")[None, None]
    mm = F.grid_sample(m, grid, mode="nearest", padding_mode="zeros", align_corners=True)[0, 0] > 0.5
    return qq, mm.cpu().numpy()


def _c2f_order(rotations, scales, score_of, prefetch=None):
    """Walk the (turn, scale) grid coarse to fine.

    Every second turn and scale (counted from those nearest 0 deg / 1.0) is tried first; the walk then climbs to the best
    of the 8 grid neighbours until none is better. score_of(i, j) runs one try (cached by the caller); prefetch(cells), if
    given, receives each step's cells just before scoring so that they can be batched. Replay on 2,200 development
    frames: same winner in 98.6-100 % of frames with ~40-60 % of the tries.
    """
    nr, ns = len(rotations), len(scales)
    r0 = int(np.argmin(np.abs(np.asarray(rotations, float))))
    s0 = int(np.argmin(np.abs(np.asarray(scales, float) - 1.0)))
    coarse = [(i, j) for i in range(nr) if (i - r0) % 2 == 0 for j in range(ns) if (j - s0) % 2 == 0]
    best, bs = None, -np.inf
    if prefetch is not None:
        prefetch(coarse)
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
        if prefetch is not None:
            prefetch(nb)
        for c in nb:
            s = score_of(*c)
            if s > bs:
                best, bs, moved = c, s, True
        if not moved:
            return


def match_dense(q, qmask, ref, rmask, uav_px, rotations=(0.0,), scales=(1.0,), search: str = "grid", **kw):
    """Try small rotations and scales of the flattened frame about its drone pixel and keep the best.

    search: "grid" (every pair) or "c2f" (coarse-to-fine walk, _c2f_order). Returns dict(uav_ref_px, score, ratio, rot,
    scale, ...) or None.
    """
    best = None
    if not np.any(rmask) or not np.any(qmask):
        return None
    deadline = kw.pop("deadline", None)
    turned = kw.pop("turned", None)        # fn(rot, sc) -> (turned q, mask, CFOG), cached per photo
    import time as _time
    # Map descriptor computed once (ref_blur softens the map); kw.setdefault(..., f()) is avoided because it would
    # evaluate f() even when the value is passed.
    if "Rdesc" not in kw:
        kw["Rdesc"] = (kw.get("feat") or cfog)(ref, rmask, kw.get("n_orient", 9),
                                               float(np.hypot(kw.get("sigma_grad", 1.0), kw.get("ref_blur", 0.0))),
                                               kw.get("sigma_space", 2.5))
    if "ref_fft" not in kw:
        kw["ref_fft"] = RefFFT(kw["Rdesc"], rmask)
    tries = []  # (rot, scale, score, drone x, y in ref px) per try, to expose look-alikes
    u = np.asarray(uav_px, float)

    feat = kw.get("feat") or cfog

    def one(rot, sc):
        nonlocal best
        if deadline is not None and best is not None and _time.perf_counter() > deadline:
            return -np.inf                 # out of time: keep the best so far
        if turned is not None:
            qq, mm, Q = turned(rot, sc)
        else:
            qq, mm = _turn(q, qmask, uav_px, rot, sc)
            Q = feat(qq, mm, kw.get("n_orient", 9), kw.get("sigma_grad", 1.0), kw.get("sigma_space", 2.5))
        m = match_translation(qq, mm, ref, rmask, **dict(kw, Qdesc=Q))
        return register(rot, sc, m, qq, mm, Q)

    def register(rot, sc, m, qq, mm, Q):
        nonlocal best
        if m is None:
            return -np.inf
        tries.append((rot, sc, m["score"], u[0] + m["dx"], u[1] + m["dy"]))
        if best is None or m["score"] > best["score"]:
            # Keep the winner's turned frame and features for the crop test and the block matches.
            best = dict(m, rot=rot, scale=sc, uav_ref_px=u + np.array([m["dx"], m["dy"]]), _turned=(qq, mm, Q))
        return m["score"]

    def one_batch(cells, rots, scs, cache):
        """Score the not-yet-scored cells of one c2f step in one batched pass."""
        from high_alt.common import fast as _fast
        todo = [c for c in cells if c not in cache]
        if (len(todo) < 2 or deadline is not None or not _fast.ON.get("batch_turns")
                or kw["ref_fft"].dev != "cuda" or kw["ref_fft"].FR is None):
            return
        got = [turned(rots[i], scs[j]) if turned is not None else
               (lambda a, b: (a, b, feat(a, b, kw.get("n_orient", 9), kw.get("sigma_grad", 1.0), kw.get("sigma_space", 2.5))))(
                   *_turn(q, qmask, uav_px, rots[i], scs[j])) for i, j in todo]
        Qs = [g[2] * g[1][..., None] for g in got]               # Qdesc * qmask, as match_translation does
        ms = match_stack(Qs, [g[1] for g in got], kw["ref_fft"], kw.get("min_overlap", 0.85), kw.get("exclude_px", 10))
        for c, g, m in zip(todo, got, ms):
            cache[c] = register(rots[c[0]], scs[c[1]], m, g[0], g[1], g[2])

    if search == "c2f" and len(rotations) * len(scales) > 4:
        rots, scs = sorted(float(r) for r in rotations), sorted(float(s) for s in scales)
        cache = {}
        _c2f_order(rots, scs, lambda i, j: cache[(i, j)] if (i, j) in cache else
                   cache.setdefault((i, j), one(rots[i], scs[j])),
                   prefetch=lambda cells: one_batch(cells, rots, scs, cache))
    elif search in ("grid", "c2f"):
        for rot in rotations:
            for sc in scales:
                one(rot, sc)
    else:
        raise ValueError(f"search must be 'grid' or 'c2f', not {search!r}")
    if best is not None:
        best["tries"] = tries
    return best


def crop_consistency(q, qmask, ref, rmask, uav_px, best, frac: float = 0.6, **kw):
    """Run the crop test and return (max_spread_px, median_spread_px).

    Matches 4 overlapping parts (left / right / top / bottom `frac` of the frame) on their own and measures how far their
    drone positions land from the whole-frame answer `best` (its rotation and scale applied first). A true match keeps
    them together; a chance peak scatters them.
    """
    kw = dict(kw)
    kw.pop("Qdesc", None)
    if "_turned" in best:          # the winning try's turned frame and features from match_dense (same numbers)
        q, qmask, Q = best["_turned"]
    else:
        q, qmask = _turn(q, qmask, uav_px, best.get("rot", 0.0), best.get("scale", 1.0))  # same turn as the answer
        Q = None
    # Not kw.setdefault(..., f()): setdefault evaluates f() even when the caller passed the value.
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


def block_matches(q, qmask, ref, rmask, uav_px, best, grid: int = 6, frac: float = 0.35, tol_px: float = 5.0,
                  local_px: int = 16, **kw):
    """Return matched points around the whole-image answer for the tilt and position refinement.

    Each block of a grid x grid lattice of overlapping blocks (`frac` of the frame each) is slid on its own, only within
    +-local_px of the whole-frame shift, and kept if it lands within tol_px of that shift. Returns (flat_px, ref_px):
    block centres in the unturned flattened frame and the matching map-window pixels.
    """
    rot, sc = best.get("rot", 0.0), best.get("scale", 1.0)
    kw = dict(kw)
    kw.pop("Qdesc", None)
    feat = kw.get("feat") or cfog
    if "_turned" in best:          # reuse the winning try's turned frame and features (same numbers)
        qq, mm, Q0 = best["_turned"]
    else:
        qq, mm = _turn(q, qmask, uav_px, rot, sc)
        Q0 = None
    if "Rdesc" not in kw:          # not setdefault, which would compute the features even when passed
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
    # Each block is matched alone against the small map patch covering +-local_px around the whole-frame answer
    # (FFTs ~6x smaller).
    L = int(local_px)
    bx, by = int(round(best["dx"])), int(round(best["dy"]))
    R = kw["Rdesc"]
    flat, refp = [], []
    boxes = []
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
            boxes.append((ya, yb, xa, xb, ry0, ry1, rx0, rx1))
    from high_alt.common import fast as _fast
    batched = None
    if boxes and _fast.ON.get("batch_blocks") and _device() == "cuda":
        batched = block_match_batch(Q, boxes, mm, R, rmask, min_overlap=0.5)
    for n, (ya, yb, xa, xb, ry0, ry1, rx0, rx1) in enumerate(boxes):
        sm = mm[ya:yb, xa:xb]
        if batched is not None:
            r = batched[n]
        else:
            r = match_translation(None, sm, None, None, Qdesc=Q[ya:yb, xa:xb], min_overlap=0.5,
                                  ref_fft=RefFFT(R[ry0:ry1, rx0:rx1], rmask[ry0:ry1, rx0:rx1]))
        if r is None:
            continue
        dxf, dyf = rx0 + r["dx"] - xa, ry0 + r["dy"] - ya              # the equivalent whole-frame shift
        if np.hypot(dxf - best["dx"], dyf - best["dy"]) > tol_px:
            continue
        yy, xx = np.nonzero(sm)
        c = np.array([xx.mean() + xa, yy.mean() + ya])                  # block centre (turned frame)
        flat.append(Ainv[:, :2] @ c + Ainv[:, 2])
        refp.append(c + np.array([dxf, dyf]))
    return np.array(flat).reshape(-1, 2), np.array(refp).reshape(-1, 2)


def match_masks(Q, masks, ref_fft, min_overlap: float = 0.5, exclude_px: int = 5):
    """Match several masked parts of one feature frame Q (h, w, C) against the map window in one batched FFT pass.

    Used for the tile votes and the crop-test parts. Same arithmetic as match_translation per mask; GPU only. Returns
    result dicts (None where match_translation would return None), in mask order.
    """
    import torch
    H, W = ref_fft.H, ref_fft.W
    h, w = Q.shape[:2]
    out = [None] * len(masks)
    if ref_fft.FR is None or ref_fft.dev != "cuda" or H < h or W < w:
        return out
    ok = [i for i, m in enumerate(masks) if float(m.sum()) >= 50]
    if not ok:
        return out
    dev = "cuda"
    Qt = torch.as_tensor(np.ascontiguousarray(Q, np.float32), device=dev)                     # (h, w, C)
    M = torch.as_tensor(np.stack([np.ascontiguousarray(masks[i], np.float32) for i in ok]), device=dev)   # (T, h, w)
    n_q = M.sum((1, 2))                                                                       # (T,)
    Qm = Qt[None] * M[..., None]                                                              # (T, h, w, C)
    mean = (Qm * M[..., None]).sum((1, 2)) / n_q[:, None]                                     # (T, C)
    Qz = (Qm - mean[:, None, None, :]) * M[..., None]
    e_q = (Qz * Qz).sum((1, 2, 3))                                                            # (T,)
    P = ref_fft.P
    FQ = torch.fft.rfft2(Qz.permute(0, 3, 1, 2), s=P)                                         # (T, C, Hp, Wp/2+1)
    Fm = torch.fft.rfft2(M, s=P)                                                              # (T, Hp, Wp/2+1)
    inv = lambda F: torch.fft.irfft2(F, s=P)[..., : H - h + 1, : W - w + 1]  # noqa: E731
    num = inv((ref_fft.FR[None] * FQ.conj()).sum(1))
    e_r = inv(ref_fft.FE[None] * Fm.conj())
    ov = inv(ref_fft.FM[None] * Fm.conj())
    score = num / torch.sqrt(torch.clamp(e_q[:, None, None] * e_r, min=1e-9))
    score = torch.where(ov / n_q[:, None, None] < min_overlap, torch.full_like(score, -1.0), score)
    T = score.shape[0]
    flat = score.reshape(T, -1)
    k = flat.argmax(1)
    sm_all = score.double().cpu().numpy()
    ks = k.cpu().numpy()
    for t, i in enumerate(ok):
        sm = sm_all[t]
        iy, ix = divmod(int(ks[t]), sm.shape[1])
        best = float(sm[iy, ix])
        s2 = sm.copy()
        s2[max(0, iy - exclude_px): iy + exclude_px + 1, max(0, ix - exclude_px): ix + exclude_px + 1] = -1.0
        second = float(s2.max())
        dx, dy = float(ix), float(iy)
        if 0 < ix < sm.shape[1] - 1:
            l, c, r = sm[iy, ix - 1], sm[iy, ix], sm[iy, ix + 1]
            den = l - 2 * c + r
            dx += 0.5 * (l - r) / den if abs(den) > 1e-9 else 0.0
        if 0 < iy < sm.shape[0] - 1:
            u, c, d = sm[iy - 1, ix], sm[iy, ix], sm[iy + 1, ix]
            den = u - 2 * c + d
            dy += 0.5 * (u - d) / den if abs(den) > 1e-9 else 0.0
        out[i] = dict(dx=dx, dy=dy, score=best, second=second, ratio=best / max(second, 1e-6), score_map=sm)
    return out


def _pick_peak(sm, k, exclude_px):
    """Return the best score, the runner-up outside exclude_px and the parabola-refined shift of one score map.

    sm is a float64 numpy map whose argmax is the flat index k; same code as the single-template paths.
    """
    iy, ix = divmod(int(k), sm.shape[1])
    best = float(sm[iy, ix])
    s2 = sm.copy()
    s2[max(0, iy - exclude_px): iy + exclude_px + 1, max(0, ix - exclude_px): ix + exclude_px + 1] = -1.0
    second = float(s2.max())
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


def match_stack(Qs, masks, ref_fft, min_overlap: float = 0.85, exclude_px: int = 10, chunk: int = 6):
    """Match T masked feature frames of the same (h, w, C) against one map window in batched FFT passes of `chunk` frames.

    Used for the turn tries of one step. Same arithmetic as match_translation per frame (_match_on_gpu); GPU only.
    Returns result dicts (None where match_translation would return None), in input order.
    """
    import torch
    H, W = ref_fft.H, ref_fft.W
    out = [None] * len(Qs)
    if not len(Qs) or ref_fft.FR is None or ref_fft.dev != "cuda":
        return out
    h, w = masks[0].shape
    if H < h or W < w:
        return out
    ok = [i for i, m in enumerate(masks) if float(m.sum()) >= 50]
    P = ref_fft.P
    inv = lambda F: torch.fft.irfft2(F, s=P)[..., : H - h + 1, : W - w + 1]  # noqa: E731
    for c0 in range(0, len(ok), int(chunk)):
        ids = ok[c0: c0 + int(chunk)]
        M = torch.as_tensor(np.stack([np.ascontiguousarray(masks[i], np.float32) for i in ids]), device="cuda")      # (T, h, w)
        Qt = torch.as_tensor(np.stack([np.ascontiguousarray(Qs[i], np.float32) for i in ids]), device="cuda")        # (T, h, w, C)
        n_q = M.sum((1, 2))
        Qm = Qt * M[..., None]
        mean = (Qm * M[..., None]).sum((1, 2)) / n_q[:, None]
        Qz = (Qm - mean[:, None, None, :]) * M[..., None]
        e_q = (Qz * Qz).sum((1, 2, 3))
        FQ = torch.fft.rfft2(Qz.permute(0, 3, 1, 2), s=P)
        Fm = torch.fft.rfft2(M, s=P)
        num = inv((ref_fft.FR[None] * FQ.conj()).sum(1))
        e_r = inv(ref_fft.FE[None] * Fm.conj())
        ov = inv(ref_fft.FM[None] * Fm.conj())
        score = num / torch.sqrt(torch.clamp(e_q[:, None, None] * e_r, min=1e-9))
        score = torch.where(ov / n_q[:, None, None] < min_overlap, torch.full_like(score, -1.0), score)
        ks = score.reshape(score.shape[0], -1).argmax(1).cpu().numpy()
        sm_all = score.double().cpu().numpy()
        for t, i in enumerate(ids):
            out[i] = _pick_peak(sm_all[t], ks[t], exclude_px)
    return out


def block_match_batch(Q, boxes, mm, R, rmask, min_overlap: float = 0.5, exclude_px: int = 10, chunk: int = 12):
    """Run the block searches of the tilt refinement in one batched FFT pass per crop size (GPU only).

    boxes: (ya, yb, xa, xb, ry0, ry1, rx0, rx1) = the block rows / cols of the turned frame and the map-feature crop
    searched. Same arithmetic as match_translation per block. Returns result dicts or None, in input order.
    """
    import torch
    out = [None] * len(boxes)
    groups = {}
    for i, (ya, yb, xa, xb, ry0, ry1, rx0, rx1) in enumerate(boxes):
        groups.setdefault((yb - ya, xb - xa, ry1 - ry0, rx1 - rx0), []).append(i)
    for (h, w, H, W), ids_all in groups.items():
        P = (fast_len(H), fast_len(W))
        inv = lambda F: torch.fft.irfft2(F, s=P)[..., : H - h + 1, : W - w + 1]  # noqa: E731
        for c0 in range(0, len(ids_all), int(chunk)):
            ids = ids_all[c0: c0 + int(chunk)]
            Qb = torch.as_tensor(np.stack([np.ascontiguousarray(Q[boxes[i][0]:boxes[i][1], boxes[i][2]:boxes[i][3]], np.float32)
                                           for i in ids]), device="cuda")                                   # (T, h, w, C)
            M = torch.as_tensor(np.stack([np.ascontiguousarray(mm[boxes[i][0]:boxes[i][1], boxes[i][2]:boxes[i][3]], np.float32)
                                          for i in ids]), device="cuda")                                    # (T, h, w)
            Rb = torch.as_tensor(np.stack([np.ascontiguousarray(R[boxes[i][4]:boxes[i][5], boxes[i][6]:boxes[i][7]], np.float32)
                                           for i in ids]), device="cuda")                                   # (T, H, W, C)
            rm = torch.as_tensor(np.stack([np.ascontiguousarray(rmask[boxes[i][4]:boxes[i][5], boxes[i][6]:boxes[i][7]], np.float32)
                                           for i in ids]), device="cuda")                                   # (T, H, W)
            n_r = rm.sum((1, 2))
            n_q = M.sum((1, 2))
            # Map side, as in RefFFT.__init__.
            rmean = (Rb * rm[..., None]).sum((1, 2)) / n_r.clamp(min=1.0)[:, None]
            Rz = (Rb - rmean[:, None, None, :]) * rm[..., None]
            E = (Rz ** 2).sum(-1)
            FR = torch.fft.rfft2(Rz.permute(0, 3, 1, 2), s=P)
            FE = torch.fft.rfft2(E, s=P)
            FM = torch.fft.rfft2(rm, s=P)
            # Template side, as in _match_on_gpu.
            Qm = Qb * M[..., None]
            mean = Qm.sum((1, 2)) / n_q[:, None]
            Qz = (Qb - mean[:, None, None, :]) * M[..., None]
            e_q = (Qz * Qz).sum((1, 2, 3))
            FQ = torch.fft.rfft2(Qz.permute(0, 3, 1, 2), s=P)
            Fm = torch.fft.rfft2(M, s=P)
            num = inv((FR * FQ.conj()).sum(1))
            e_r = inv(FE * Fm.conj())
            ov = inv(FM * Fm.conj())
            score = num / torch.sqrt(torch.clamp(e_q[:, None, None] * e_r, min=1e-9))
            score = torch.where(ov / n_q[:, None, None] < min_overlap, torch.full_like(score, -1.0), score)
            ks = score.reshape(score.shape[0], -1).argmax(1).cpu().numpy()
            sm_all = score.double().cpu().numpy()
            nr, nq = n_r.cpu().numpy(), n_q.cpu().numpy()
            for t, i in enumerate(ids):
                if nr[t] < 50 or nq[t] < 50:            # nothing to match (match_translation returns None)
                    continue
                out[i] = _pick_peak(sm_all[t], ks[t], exclude_px)
    return out
