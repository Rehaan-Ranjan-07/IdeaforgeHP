"""Whole-area search: find the drone when the start point can be kilometres off (start point up to 5 km away).

Plan (all after PPT flattening, so direction and scale are known):
  1. COARSE: shrink the flattened frame and a map window covering the whole search square to a coarse pixel size (so
     the window fits in ~max_px pixels), slide the frame over it with the CFOG edge-direction score
     (ppt/matching/dense.py) for 9 turns (and up to 4 photo scales that follow the DEM ground height), and keep the
     best separated peaks, in coarse-score order. Their scores s1 >= s2 >= ... feed the refusal rule
     (ppt/search/reject.py, applied by ppt/search/locate.py).
  2. FINE: only the top-K peaks (K = topk, default 4) get the precise whole-picture search (localize_dense) in a small
     window, re-flattened with the ground height at that candidate (DEM): exact position, fine score, crop test.
  3. DECIDE (coarse rank): the candidate with the highest COARSE score among those with fine score >= min_score and
     crop spread <= limit, else the highest coarse score among the matched ones; then a +-250 m re-check around it and
     the tilt refinement of the winner.
"""
from __future__ import annotations

import time
from dataclasses import replace

import cv2
import numpy as np

from ..matching.dense import RefFFT, _turn, cfog, match_translation
from ..photo.rectify import footprint_window
from .pipeline import Frame, crop_from_state, finish_from_state, localize_dense, reference_window
from .. import fast as _fast
from ..pace import Pacer
from ..photo.rectify import footprint_window, rectify


# ----------------------------------------------------------------------------- GPU edge-direction features
def _gauss1d(sigma):
    r = max(1, int(round(4 * sigma)))           # OpenCV uses ~8 sigma + 1 taps for float images
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def cfog_torch(img, mask=None, n_orient: int = 9, sigma_grad: float = 1.0, sigma_space: float = 2.5,
               as_tensor: bool = False):
    """Same features as ppt.matching.dense.cfog, computed with torch (GPU if available). Returns numpy (H, W, C), or a
    torch tensor (H, W, C) left on the device when as_tensor=True (saves a big copy for whole-area searches)."""
    import torch
    import torch.nn.functional as F
    from ..device import device
    dev = device()
    a = img.astype(np.float32)
    if a.ndim == 3:
        a = a.mean(-1)
    v = a[mask] if mask is not None and mask.any() else a.ravel()
    if v.size > 2_000_000:
        v = v[:: v.size // 2_000_000]
    lo, hi = np.percentile(v, [1, 99]) if v.size else (0.0, 1.0)
    # contrast stretch + masked fill on the GPU with numpy's exact arithmetic (identical output, ~0.4 s less for a
    # 5000 px map window): numpy 2 does (a - lo) / d in float64, clips, casts to float32; np.median of float32 =
    # middle value, or the float32 mean of the middle pair
    t = torch.from_numpy(a).to(dev)
    t = ((t.double() - float(lo)) / float(max(hi - lo, 1e-6))).clamp_(0.0, 1.0).float()
    if mask is not None:
        mt = torch.from_numpy(np.ascontiguousarray(mask, bool)).to(dev)
        med = 0.0
        if mask.any():
            vals = t[mt]
            n = int(vals.numel())
            if n % 2:
                med = float(torch.kthvalue(vals, n // 2 + 1).values)
            else:
                x, y = float(torch.kthvalue(vals, n // 2).values), float(torch.kthvalue(vals, n // 2 + 1).values)
                med = float(np.mean(np.array([x, y], np.float32)))
            del vals
        t = torch.where(mt, t, torch.tensor(med, dtype=torch.float32, device=dev))
    t = t[None, None]

    def blur(x, sigma):
        k = torch.from_numpy(_gauss1d(sigma)).to(dev)
        c, r = x.shape[1], (len(k) - 1) // 2
        x = F.pad(x, (r, r, 0, 0), mode="reflect")
        x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
        x = F.pad(x, (0, 0, r, r), mode="reflect")
        return F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)

    from ..matching import dense as _dense
    ksize = _dense.EDGE["ksize"]               # same kernel as dense.cfog (default sobel3)
    th = torch.arange(n_orient, device=dev, dtype=torch.float32) * np.pi / n_orient

    def sep(x, kx, ky):                         # separable correlation (like cv2.sepFilter2D), reflect-101 border
        rx, ry = (len(kx) - 1) // 2, (len(ky) - 1) // 2
        x = F.conv2d(F.pad(x, (rx, rx, 0, 0), mode="reflect"), torch.from_numpy(kx).to(dev).view(1, 1, 1, -1))
        return F.conv2d(F.pad(x, (0, 0, ry, ry), mode="reflect"), torch.from_numpy(ky).to(dev).view(1, 1, -1, 1))

    with torch.no_grad():
        t = blur(t, sigma_grad)
        if ksize == 3:
            sob = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev)
            tp = F.pad(t, (1, 1, 1, 1), mode="reflect")
            gx = F.conv2d(tp, sob.view(1, 1, 3, 3))
            gy = F.conv2d(tp, sob.t().contiguous().view(1, 1, 3, 3))
        else:
            (xk, yk), (xk2, yk2) = _dense.deriv_kernels(ksize)
            gx, gy = sep(t, xk, yk), sep(t, xk2, yk2)
        ch = (gx * torch.cos(th).view(1, -1, 1, 1) + gy * torch.sin(th).view(1, -1, 1, 1)).abs()
        ch = blur(ch, sigma_space)
        ch = 0.25 * torch.roll(ch, 1, 1) + 0.5 * ch + 0.25 * torch.roll(ch, -1, 1)
        nrm = torch.linalg.vector_norm(ch, dim=1, keepdim=True)
        ch = ch / (nrm + 1e-6)
        if mask is not None:
            ch = ch * torch.from_numpy(mask).to(dev)[None, None].float()
        if as_tensor:
            return ch[0].permute(1, 2, 0)
        out = ch[0].permute(1, 2, 0).contiguous().cpu().numpy()
    return out


def features(img, mask=None, n_orient: int = 9, sigma_grad: float = 1.0, sigma_space: float = 2.5):
    """CFOG features, on the GPU when torch + CUDA are available, else OpenCV on the CPU (identical output)."""
    try:
        from ..device import device
        if device() == "cuda":
            return cfog_torch(img, mask, n_orient, sigma_grad, sigma_space)
    except Exception:
        pass
    return cfog(img, mask, n_orient, sigma_grad, sigma_space)


# ----------------------------------------------------------------------------- helpers
def flatten(frame: Frame, gsd: float, max_off_nadir_deg: float = 60.0):
    """PPT-flatten a frame at `gsd` m/px -> (img, mask, drone pixel)."""
    R = frame.adapter.R_nc(*frame.att)
    win = footprint_window(frame.cam, R, frame.h, gsd, max_off_nadir_deg)
    q, qm = rectify(frame.img, frame.cam, R, frame.h, win, max_off_nadir_deg)
    qm &= (q > 0) if q.ndim == 2 else (q.max(-1) > 0)
    return q, qm, win.origin_px


def shrink(q, qm, uav_px, factor):
    """Resize the flattened frame by `factor` (<1 = coarser) with area averaging."""
    if abs(factor - 1) < 1e-6:
        return q.astype(np.float32), qm, np.asarray(uav_px, float)
    h, w = qm.shape
    nw, nh = max(8, int(round(w * factor))), max(8, int(round(h * factor)))
    qq = cv2.resize(np.where(qm, q, 0).astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
    mm = cv2.resize(qm.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
    qq = np.where(mm > 1e-3, qq / np.maximum(mm, 1e-3), 0)  # mask-normalised average
    u = (np.asarray(uav_px, float) + 0.5) * np.array([nw / w, nh / h]) - 0.5
    return qq.astype(np.float32), mm > 0.99, u


# ----------------------------------------------------------------------------- pooled coarse features
# "Pooled" fingerprint for the coarse search: edge directions computed at a K-times finer pixel size, then averaged
# into the coarse cells (like HOG cells). Shrinking the picture first blurs away roads, roof edges and field borders
# that are only a few metres wide; pooling keeps their directions. Coarse-rank test on the 36 low-altitude dev frames
# (scripts/a4_coarse_recall.py, 2 m cells): true spot in the top 16 for 94% (pool2s3) vs 83% (shrink first).
def pool_feat(F, K, renorm=True):
    """(h, w, C) torch features -> (h//K, w//K, C) cell averages, re-normalised per cell."""
    import torch.nn.functional as tF
    p = tF.avg_pool2d(F.permute(2, 0, 1)[None], K, K)[0].permute(1, 2, 0)
    if renorm:
        p = p / (p.norm(dim=-1, keepdim=True) + 1e-6)
    return p


def pooled_map_features(ref_sampler, win, K, sigma_space=3.0, tile=2048, pad=24):
    """Coarse map features (win.height, win.width, 9) on the GPU, from CFOG on a K-times finer map read tile by
    tile (bounded memory) -> (torch tensor, valid mask). Fine pixel centres K*i + (K-1)/2 = coarse pixel i."""
    import torch
    from ..photo.rectify import Window
    from ..matching.dense import edge_support_px
    pad = max(pad, edge_support_px(1.0, sigma_space))   # a larger edge kernel needs a wider tile overlap
    H, W = win.height, win.width
    from ..device import device
    R = torch.zeros((H, W, 9), dtype=torch.float32, device=device())
    valid = np.zeros((H, W), bool)
    tc = tile // K                                    # coarse cells per tile side
    pc = int(np.ceil(pad / K))                        # padding in coarse cells (blur support)
    for y0 in range(0, H, tc):
        for x0 in range(0, W, tc):
            h, w = min(tc, H - y0), min(tc, W - x0)
            ya, xa = max(0, y0 - pc), max(0, x0 - pc)
            yb, xb = min(H, y0 + h + pc), min(W, x0 + w + pc)
            wf = Window(win.gsd / K, (xb - xa) * K, (yb - ya) * K,
                        (win.col0 - xa) * K + (K - 1) / 2, (win.row0 - ya) * K + (K - 1) / 2)
            img, v = ref_sampler(wf)
            if not v.any():
                continue
            P = pool_feat(cfog_torch(img, v, as_tensor=True, sigma_space=sigma_space), K)
            vm = cv2.resize(v.astype(np.float32), (xb - xa, yb - ya), interpolation=cv2.INTER_AREA) > 0.999
            P = P * torch.from_numpy(vm).to(R.device)[..., None].float()
            R[y0:y0 + h, x0:x0 + w] = P[y0 - ya:y0 - ya + h, x0 - xa:x0 - xa + w]
            valid[y0:y0 + h, x0:x0 + w] = vm[y0 - ya:y0 - ya + h, x0 - xa:x0 - xa + w]
            del P, img, v
    return R, valid


def pooled_template(qq, mm, K, sigma_space=3.0):
    """Turned fine frame (at coarse/K px) -> pooled coarse features (numpy) + cell mask (only full cells)."""
    h, w = (mm.shape[0] // K) * K, (mm.shape[1] // K) * K
    Q = pool_feat(cfog_torch(qq[:h, :w], mm[:h, :w], as_tensor=True, sigma_space=sigma_space), K).cpu().numpy()
    M = cv2.resize(mm[:h, :w].astype(np.float32), (w // K, h // K), interpolation=cv2.INTER_AREA) > 0.999
    return Q, M


def top_peaks(score, k, nms_px):
    """Top-k local maxima of a score map, at least nms_px apart. Returns list of (x, y, value)."""
    s = score.copy()
    out = []
    h, w = s.shape
    for _ in range(k):
        i = int(np.argmax(s))
        y, x = divmod(i, w)
        v = float(s[y, x])
        if not np.isfinite(v) or v <= -0.5:
            break
        out.append((x, y, v))
        y0, y1 = max(0, y - nms_px), min(h, y + nms_px + 1)
        x0, x1 = max(0, x - nms_px), min(w, x + nms_px + 1)
        s[y0:y1, x0:x1] = -1.0
    return out


def coarse_peaks_gpu(R, rmask, templates, k, nms_px, min_overlap=0.85):
    """All-on-GPU coarse search: masked normalised correlation of every template (turn tries) against the map
    features R (H, W, C), max over templates, then the top-k peaks (nms_px apart). Only the peaks leave the GPU.
    templates: list of (Qz (h, w, C) zero-mean masked features, qm (h, w) mask, tag). Returns [(x, y, score, tag)]."""
    import torch
    from ..device import device
    dev = device()
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev)  # noqa: E731
    H, W = rmask.shape
    spec = ref_spectra_gpu(R, rmask)                       # one channel at a time (low GPU memory)
    FR, FE, FM = spec["FR"], spec["FE"], spec["FM"]
    HP, WP = spec["P"]                                     # padded FFT size (same results, faster)
    best, best_tag = None, None
    for j, (Qz, qm, tag) in enumerate(templates):
        h, w = qm.shape
        n_q = float(qm.sum())
        if n_q < 50 or h > H or w > W:
            continue
        acc = None
        for c in range(Qz.shape[-1]):
            prod = FR[c] * torch.fft.rfft2(t(Qz[..., c]), s=(HP, WP)).conj()
            acc = prod if acc is None else acc.add_(prod)
            del prod
        num = torch.fft.irfft2(acc, s=(HP, WP))[: H - h + 1, : W - w + 1]
        del acc
        FQ = None
        Fm = torch.fft.rfft2(t(qm), s=(HP, WP))
        e_r = torch.fft.irfft2(FE * Fm.conj(), s=(HP, WP))[: H - h + 1, : W - w + 1]
        ov = torch.fft.irfft2(FM * Fm.conj(), s=(HP, WP))[: H - h + 1, : W - w + 1] / n_q
        e_q = float((Qz.astype(np.float64) ** 2).sum())
        sc = num / torch.sqrt((e_q * e_r).clamp(min=1e-9))
        sc[ov < min_overlap] = -1.0
        if best is None:
            best, best_tag = sc, torch.full(sc.shape, j, dtype=torch.int16, device=dev)
        else:
            if sc.shape != best.shape:  # templates of different size: compare on the common part
                hh, ww = min(sc.shape[0], best.shape[0]), min(sc.shape[1], best.shape[1])
                sc, best, best_tag = sc[:hh, :ww], best[:hh, :ww], best_tag[:hh, :ww]
            upd = sc > best
            best = torch.where(upd, sc, best)
            best_tag = torch.where(upd, torch.full_like(best_tag, j), best_tag)
        del FQ, Fm, num, e_r, ov, sc
    if best is None:
        return []
    out = []
    s = best.clone()
    for _ in range(k):
        i = int(torch.argmax(s))
        y, x = divmod(i, s.shape[1])
        v = float(s[y, x])
        if v <= -0.5:
            break
        out.append((x, y, v, templates[int(best_tag[y, x])][2]))
        s[max(0, y - nms_px): y + nms_px + 1, max(0, x - nms_px): x + nms_px + 1] = -1.0
    del best, best_tag, s, FR, FE, FM
    torch.cuda.empty_cache()
    return out


def ref_spectra_gpu(R, rmask):
    """Map-side FFTs for the masked normalised correlation, one channel at a time (low GPU memory: a 5 km disc at
    2 m/px is ~5000 x 5000 x 9). R: (H, W, C) numpy or torch. Returns dict(FR=[C x (H, W//2+1)], FE, FM, H, W)."""
    import torch
    from ..device import device
    dev = device()
    H, W = rmask.shape
    rm = torch.from_numpy(np.ascontiguousarray(rmask, np.float32)).to(dev)
    Rt = torch.from_numpy(np.ascontiguousarray(R, np.float32)).to(dev) if isinstance(R, np.ndarray) else R
    n = rm.sum().clamp(min=1)
    from ..matching.dense import fast_len
    P = (fast_len(H), fast_len(W))         # FFT size: zero-padded to 2/3/5/7 factors (awkward sizes were up to 7x slower)
    FR, E = [], torch.zeros((H, W), device=dev)
    pacer = Pacer(dev == "cuda")           # serving: rest the GPU between the full-grid FFTs (ppt/pace.py; same numbers)
    for c in range(Rt.shape[-1]):
        x = Rt[..., c]
        x = (x - (x * rm).sum() / n) * rm
        E += x * x
        FR.append(torch.fft.rfft2(x, s=P))
        del x
        pacer.step()
    out = dict(FR=FR, FE=torch.fft.rfft2(E, s=P), FM=torch.fft.rfft2(rm, s=P), H=H, W=W, P=P)
    del E, rm
    return out


def _rfft2_small(x, H, W):
    """rfft2 of a small (h, w) array zero-padded to (H, W): row FFTs only over the h non-zero rows, then the column
    FFTs (= torch.fft.rfft2(x, s=(H, W)), ~30% cheaper for templates much smaller than the map)."""
    import torch
    return torch.fft.fft(torch.fft.rfft(x, n=W, dim=1), n=H, dim=0)


def score_map_gpu(spec, templates, min_overlap=0.85, band_bits=None):
    """Score every template against the map spectra -> (score, tag_idx) in DRONE-PIXEL coordinates of the map
    window: score[y, x] = best score with the drone at window pixel (x, y).
    templates: list of (Qz (h, w, C), qm (h, w), tag, (ux, uy) int drone pixel in the template, band).
    band_bits (H, W int32): bit b set where band b (a photo scale) may score - the frame scale has to fit the ground
    height there (a place can accept several neighbouring scales); None = every template scores everywhere.
    The channel sum is accumulated in place against conj(map spectra) computed once per photo, each band's mask is
    built once, and only the template's own placement area of the best-score map is updated."""
    import torch
    from ..device import device
    dev = device()
    H, W = spec["H"], spec["W"]
    HP, WP = spec.get("P", (H, W))        # FFT size (padded); the valid part / map size stays H x W
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev)  # noqa: E731
    bb = None if band_bits is None else torch.from_numpy(np.ascontiguousarray(band_bits, np.int32)).to(dev)
    band_off = {}                          # band -> bool map "this band may NOT score here" (built once per band)

    def _off(band):
        if band not in band_off:
            band_off[band] = ((bb >> int(band)) & 1) == 0
        return band_off[band]

    if "FRc" not in spec:                  # conj(map spectra) once per photo, in place (no extra GPU memory):
        FR = spec.pop("FR")                # sum_c conj(FR_c) FQ_c = conj(sum_c FR_c conj(FQ_c))
        for i in range(len(FR)):
            FR[i] = torch.conj_physical_(FR[i])
        spec["FRc"] = FR
    FRc = spec["FRc"]
    best = torch.full((H, W), -1.0, device=dev)
    best_tag = torch.full((H, W), -1, dtype=torch.int16, device=dev)
    for j, (Qz, qm, tag, uxy, band) in enumerate(templates):
        h, w = qm.shape
        n_q = float(qm.sum())
        if n_q < 50 or h > H or w > W:
            continue
        acc = None
        for c in range(Qz.shape[-1]):
            FQ = _rfft2_small(t(Qz[..., c]), HP, WP)
            if acc is None:
                acc = FQ.mul_(FRc[c])
            else:
                acc.addcmul_(FRc[c], FQ)
            del FQ
        acc = torch.conj_physical_(acc)
        num = torch.fft.irfft2(acc, s=(HP, WP))[: H - h + 1, : W - w + 1]
        del acc
        Fm = _rfft2_small(t(qm), HP, WP).conj()
        e_r = torch.fft.irfft2(spec["FE"] * Fm, s=(HP, WP))[: H - h + 1, : W - w + 1]
        ov = torch.fft.irfft2(spec["FM"] * Fm, s=(HP, WP))[: H - h + 1, : W - w + 1] / n_q
        del Fm
        e_q = float((Qz.astype(np.float64) ** 2).sum())
        sc = num / torch.sqrt((e_q * e_r).clamp(min=1e-9))
        sc.masked_fill_(ov < min_overlap, -1.0)
        del num, e_r, ov
        ux, uy = int(uxy[0]), int(uxy[1])                    # template top-left (x, y) -> drone pixel (x+ux, y+uy)
        x0, y0 = max(0, -ux), max(0, -uy)
        x1, y1 = min(sc.shape[1], W - ux), min(sc.shape[0], H - uy)
        if x1 <= x0 or y1 <= y0:
            continue
        ys, xs = slice(y0 + uy, y1 + uy), slice(x0 + ux, x1 + ux)
        S = sc[y0:y1, x0:x1]
        if bb is not None:
            S = S.masked_fill(_off(band)[ys, xs], -1.0)
        reg = best[ys, xs]
        upd = S > reg
        reg.copy_(torch.where(upd, S, reg))
        best_tag[ys, xs].masked_fill_(upd, j)
        del sc, S, upd
    return best, best_tag


# ----------------------------------------------------------------------------- FAST: GPU-resident coarse templates
_GK = {}


def _gk(sigma, dev):
    """Gaussian kernel tensor, cached per (sigma, device) (the original uploads it on every call)."""
    import torch
    key = (round(float(sigma), 6), str(dev))
    if key not in _GK:
        _GK[key] = torch.from_numpy(_gauss1d(sigma)).to(dev)
    return _GK[key]


def cfog_batch_t(imgs, masks, n_orient: int = 9, sigma_grad: float = 1.0, sigma_space: float = 2.5):
    """CFOG features of B same-size (h, w) images in one pass, left on the GPU: torch (B, h, w, C). Per image the same
    maths as cfog_torch(img, mask, as_tensor=True) (1-99 % stretch over the valid pixels, median fill, blur, Sobel, 9
    unsigned directions, blur, orientation smoothing, L2 norm, mask); the percentiles / median come from torch.nanquantile
    on the GPU (no CPU round trip, no sync): equal to numpy's up to float rounding."""
    import torch
    import torch.nn.functional as F
    from ..device import device
    from ..matching import dense as _dense
    dev = device()
    a = torch.from_numpy(np.ascontiguousarray(np.stack([np.asarray(i, np.float32) for i in imgs]))).to(dev)   # (B, h, w)
    mk = torch.from_numpy(np.ascontiguousarray(np.stack([np.asarray(m, bool) for m in masks]))).to(dev)
    B = a.shape[0]
    nan = torch.tensor(float("nan"), device=dev)
    qs = torch.tensor([0.01, 0.99], device=dev, dtype=torch.float32)
    lohi = torch.nan_to_num(torch.nanquantile(torch.where(mk, a, nan).reshape(B, -1), qs, dim=1), nan=0.0)   # (2, B)
    lo, hi = lohi[0].double(), lohi[1].double()
    t = ((a.double() - lo[:, None, None]) / (hi - lo).clamp(min=1e-6)[:, None, None]).clamp_(0.0, 1.0).float()
    med = torch.nan_to_num(torch.nanquantile(torch.where(mk, t, nan).reshape(B, -1), 0.5, dim=1), nan=0.0)
    t = torch.where(mk, t, med[:, None, None])[:, None]                                                      # (B, 1, h, w)

    def blur(x, sigma):
        k = _gk(sigma, dev)
        c, r = x.shape[1], (len(k) - 1) // 2
        x = F.pad(x, (r, r, 0, 0), mode="reflect")
        x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
        x = F.pad(x, (0, 0, r, r), mode="reflect")
        return F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)

    ksize = _dense.EDGE["ksize"]
    th = torch.arange(n_orient, device=dev, dtype=torch.float32) * np.pi / n_orient
    with torch.no_grad():
        t = blur(t, sigma_grad)
        if ksize == 3:
            sob = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev)
            tp = F.pad(t, (1, 1, 1, 1), mode="reflect")
            gx = F.conv2d(tp, sob.view(1, 1, 3, 3))
            gy = F.conv2d(tp, sob.t().contiguous().view(1, 1, 3, 3))
        else:
            (xk, yk), (xk2, yk2) = _dense.deriv_kernels(ksize)

            def sep(x, kx, ky):
                rx, ry = (len(kx) - 1) // 2, (len(ky) - 1) // 2
                x = F.conv2d(F.pad(x, (rx, rx, 0, 0), mode="reflect"), torch.from_numpy(kx).to(dev).view(1, 1, 1, -1))
                return F.conv2d(F.pad(x, (0, 0, ry, ry), mode="reflect"), torch.from_numpy(ky).to(dev).view(1, 1, -1, 1))
            gx, gy = sep(t, xk, yk), sep(t, xk2, yk2)
        ch = (gx * torch.cos(th).view(1, -1, 1, 1) + gy * torch.sin(th).view(1, -1, 1, 1)).abs()
        ch = blur(ch, sigma_space)
        ch = 0.25 * torch.roll(ch, 1, 1) + 0.5 * ch + 0.25 * torch.roll(ch, -1, 1)
        ch = ch / (torch.linalg.vector_norm(ch, dim=1, keepdim=True) + 1e-6)
        ch = ch * mk[:, None].float()
    return ch.permute(0, 2, 3, 1)                                                                         # (B, h, w, C)


def templates_gpu(q, qm, uav, bands, fx, g_c, K, rotations, pool_sigma):
    """Coarse templates for every (band, turn), built on the GPU in one batch per band (FAST coarse_gpu). Same templates as the
    loop in _coarse_search_bands, but features, zero-mean and energy stay on the GPU. Returns a list of
    (Qz (h, w, C) tensor, qmf (h, w) tensor, (rot, band height), (ux, uy) ints, band index, n_q, e_q)."""
    import torch
    import torch.nn.functional as tF
    from ..device import device
    dev = device()
    out = []
    for b, hb in enumerate(bands):
        qc, mc, uc = shrink(q, qm, uav, (hb / fx) / (g_c / K))
        turned = [_turn(qc, mc, uc, rot, 1.0) for rot in rotations]
        if K > 1:
            h, w = (mc.shape[0] // K) * K, (mc.shape[1] // K) * K
            Q = cfog_batch_t([t[0][:h, :w] for t in turned], [t[1][:h, :w] for t in turned], sigma_space=pool_sigma)
            Q = tF.avg_pool2d(Q.permute(0, 3, 1, 2), K, K)
            Q = (Q / (Q.norm(dim=1, keepdim=True) + 1e-6)).permute(0, 2, 3, 1)               # pool_feat, per cell renorm
            cells = [cv2.resize(t[1][:h, :w].astype(np.float32), (w // K, h // K), interpolation=cv2.INTER_AREA) > 0.999
                     for t in turned]
            u = (np.asarray(uc, float) + 0.5) / K - 0.5
        else:
            Q = cfog_batch_t([t[0] for t in turned], [t[1] for t in turned])
            cells = [t[1] for t in turned]
            u = np.asarray(uc, float)
        Mf = torch.from_numpy(np.ascontiguousarray(np.stack(cells), np.float32)).to(dev)     # (B, h, w)
        n_q_t = Mf.sum((1, 2))
        mean = (Q * Mf[..., None]).sum((1, 2)) / n_q_t.clamp(min=1)[:, None]
        Qz = (Q - mean[:, None, None, :]) * Mf[..., None]
        e_q_t = (Qz.double() ** 2).sum((1, 2, 3))
        n_q, e_q = n_q_t.cpu().numpy(), e_q_t.cpu().numpy()                                  # one sync per band
        for i, rot in enumerate(rotations):
            out.append((Qz[i], Mf[i], (rot, float(hb)), (int(round(u[0])), int(round(u[1]))), b, float(n_q[i]), float(e_q[i])))
    return out


def score_map_gpu_t(spec, templates, min_overlap=0.85, band_bits=None):
    """score_map_gpu for GPU-resident templates (templates_gpu): the same maths, without the per-template syncs
    (n_q / e_q are precomputed) and with the three inverse FFTs (correlation, map energy, overlap) in one batched call."""
    import torch
    from ..device import device
    dev = device()
    H, W = spec["H"], spec["W"]
    HP, WP = spec.get("P", (H, W))
    bb = None if band_bits is None else torch.from_numpy(np.ascontiguousarray(band_bits, np.int32)).to(dev)
    band_off = {}

    def _off(band):
        if band not in band_off:
            band_off[band] = ((bb >> int(band)) & 1) == 0
        return band_off[band]

    if "FRc" not in spec:
        FR = spec.pop("FR")
        for i in range(len(FR)):
            FR[i] = torch.conj_physical_(FR[i])
        spec["FRc"] = FR
    FRc = spec["FRc"]
    best = torch.full((H, W), -1.0, device=dev)
    best_tag = torch.full((H, W), -1, dtype=torch.int16, device=dev)
    # serving: rest the GPU after every full-grid FFT and every multiply-accumulate (ppt/pace.py, constants.json serve.coarse_gpu_duty). It only
    # waits and sleeps, so the scores are the same; without it this loop is seconds of unbroken memory traffic, which resets the test Orin NX.
    pacer = Pacer(dev == "cuda")
    for j, (Qz, qmf, tag, uxy, band, n_q, e_q) in enumerate(templates):
        h, w = qmf.shape
        if n_q < 50 or h > H or w > W:
            continue
        acc = None
        for c in range(Qz.shape[-1]):
            FQ = _rfft2_small(Qz[..., c].contiguous(), HP, WP)
            pacer.step()
            if acc is None:
                acc = FQ.mul_(FRc[c])
            else:
                acc.addcmul_(FRc[c], FQ)
            del FQ
            pacer.step()
        acc = torch.conj_physical_(acc)
        Fm = _rfft2_small(qmf, HP, WP).conj()
        pacer.step()
        inv = torch.fft.irfft2(torch.stack([acc, spec["FE"] * Fm, spec["FM"] * Fm]), s=(HP, WP))[:, : H - h + 1, : W - w + 1]
        del acc, Fm
        pacer.step()
        num, e_r, ov = inv[0], inv[1], inv[2] / n_q
        sc = num / torch.sqrt((e_q * e_r).clamp(min=1e-9))
        sc.masked_fill_(ov < min_overlap, -1.0)
        del inv, num, e_r, ov
        ux, uy = int(uxy[0]), int(uxy[1])
        x0, y0 = max(0, -ux), max(0, -uy)
        x1, y1 = min(sc.shape[1], W - ux), min(sc.shape[0], H - uy)
        if x1 <= x0 or y1 <= y0:
            continue
        ys, xs = slice(y0 + uy, y1 + uy), slice(x0 + ux, x1 + ux)
        S = sc[y0:y1, x0:x1]
        if bb is not None:
            S = S.masked_fill(_off(band)[ys, xs], -1.0)
        reg = best[ys, xs]
        upd = S > reg
        reg.copy_(torch.where(upd, S, reg))
        best_tag[ys, xs].masked_fill_(upd, j)
        del sc, S, upd
    return best, best_tag


def peaks_gpu(score, k, nms_px):
    """Top-k peaks (x, y, value, index) of a GPU score map, at least nms_px apart."""
    import torch
    s = score.clone()
    out = []
    for _ in range(k):
        i = int(torch.argmax(s))
        y, x = divmod(i, s.shape[1])
        v = float(s[y, x])
        if v <= -0.5:
            break
        out.append((x, y, v))
        s[max(0, y - nms_px): y + nms_px + 1, max(0, x - nms_px): x + nms_px + 1] = -1.0
    del s
    return out


def scale_bands(h, tol, unc, max_bands=6, h_ref=None):
    """Band heights on a log grid (spacing 2*tol, anchored at h_ref) that the places in the search disc need: a
    place with height h may be at any height in h*(1 +- unc), so it needs every grid band within unc + tol of h.
    Keeps the max_bands bands needed by most places."""
    lh = np.log(np.asarray(h, float))
    lh = lh[np.isfinite(lh)]
    if lh.size == 0:
        return np.array([h_ref]) if h_ref else np.array([])
    c0 = np.log(h_ref) if h_ref else float(np.median(lh))
    k0 = int(np.floor((lh.min() - unc - tol - c0) / (2 * tol)))
    k1 = int(np.ceil((lh.max() + unc + tol - c0) / (2 * tol)))
    centres = c0 + 2 * tol * np.arange(k0, k1 + 1)
    need = np.array([(np.abs(lh - c) <= unc + tol + 1e-9).sum() for c in centres])
    keep = [i for i in np.argsort(-need, kind="stable")[:max_bands] if need[i] >= max(1, 0.01 * lh.size)]
    return np.exp(centres[keep])


def height_grid(height_fn, win, step_px):
    """Flying height above ground on a sparse grid of the window (every step_px pixels) -> (h grid, xs, ys)."""
    xs = np.arange(0, win.width, step_px, dtype=float)
    ys = np.arange(0, win.height, step_px, dtype=float)
    X, Y = np.meshgrid(xs, ys)
    ne = win.px_to_ne(np.column_stack([X.ravel(), Y.ravel()]))
    return np.asarray(height_fn(ne), float).reshape(X.shape), xs, ys


# ----------------------------------------------------------------------------- coarse search
# Tested settings (Rajasthan 182, 25 Nov 2026): turn tries of the coarse pass -12..12 deg in 3 deg steps (9 FFT passes
# per photo scale), of the precise checks -12..12 in 1.5 deg steps walked coarse-to-fine (17 tries).
AREA_COARSE_ROTATIONS = (-12.0, -9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0)
ROTATIONS_WIDE = tuple(v / 10 for v in range(-120, 121, 15))   # -12, -10.5, ..., 12 (17 tries; no longer used by the pipeline, kept for old scripts)
# Whole-area precise checks (29 Nov 2026): -10..10 deg in 2 deg steps (11 tries, walked coarse-to-fine) in a FIXED
# +-60 m window. Every right answer of Rajasthan 182 / 108 used a turn between -6 and +4.5 deg (251 of 251); turns
# beyond +-10 occurred only on wrong matches. 60 m = 2 sigma at the highest frames (sigma 30 m at 2000 m) and above the
# coarse-peak-to-truth distance (p99 51 m, max 57 m on Rajasthan 182). See design_decisions/fine_stage_settings.md.
FINE_ROTATIONS = tuple(float(v) for v in range(-10, 11, 2))
FINE_WINDOW_M = 60.0


def coarse_search(frame, ref_sampler, start_ne, radius_m, max_px=5000, rotations=AREA_COARSE_ROTATIONS, topk=4,
                  max_off_nadir_deg=60.0, height_fn=None, max_bands=4, min_height_m=20.0, smooth_frac=0.5,
                  band_px=4.0, pool=1, pool_sigma=3.0, pre=None):
    """Slide the (shrunk) flattened frame over the whole search square. Returns (candidates, info):
    candidates = list of dict(ne=(n, e), score, rot[, band_h]) in coarse-score order (map frame metres), at most topk.
    height_fn(ne (N, 2) map-frame metres) -> flying height above the ground there (N,), from the DEM. If given (and
    CUDA), the frame scale follows the ground height everywhere in the square (up to max_bands photo scales, each
    scoring only where it fits; places where the drone would be below ground are skipped). Without a DEM: one scale
    (the metadata altitude) on the GPU, or the CPU fallback.
    pool=K > 1 (with a DEM): pooled fingerprint (see pooled_map_features); K is capped so the fine pixel is never finer
    than the photo's own pixel (active for low frames only)."""
    try:
        from ..device import device
        on_gpu = device() == "cuda"
    except Exception:
        on_gpu = False
    if height_fn is not None and on_gpu:
        return _coarse_search_bands(frame, ref_sampler, start_ne, radius_m, max_px, rotations, topk, max_off_nadir_deg,
                                    height_fn, max_bands, min_height_m, smooth_frac, band_px, pool, pool_sigma, pre=pre)
    gsd0 = frame.h / frame.cam.fx
    q, qm, uav = flatten(frame, gsd0, max_off_nadir_deg)
    fp_m = max(qm.shape) * gsd0                                   # rough footprint size
    g_c = max(gsd0, (2 * radius_m + fp_m) / max_px)
    qc, mc, uc = shrink(q, qm, uav, gsd0 / g_c)
    t0 = time.perf_counter()
    win = reference_window(frame, start_ne, g_c, radius_m, max_off_nadir_deg)
    ref, rv = ref_sampler(win)
    t_map = time.perf_counter() - t0
    R = cfog_torch(ref, rv, as_tensor=True) if on_gpu else features(ref, rv)
    del ref
    t_feat = time.perf_counter() - t0 - t_map
    info = dict(coarse_gsd=g_c, frame_px=mc.shape, window_px=rv.shape, footprint_m=fp_m, t_map=t_map, t_feat=t_feat)
    nms_px = max(3, int(round(max(150.0, fp_m / 3) / g_c)))
    if on_gpu:  # no DEM: one photo scale, everything on the GPU, only the peaks come back
        tmpl = []
        for rot in rotations:
            qq, mm = _turn(qc, mc, uc, rot, 1.0)
            Q = features(qq, mm)
            qmf = mm.astype(np.float32)
            Qz = (Q - Q[mm].mean(0)) * qmf[..., None] if mm.any() else Q
            tmpl.append((Qz, qmf, rot))
        peaks = coarse_peaks_gpu(R, rv, tmpl, topk, nms_px)
        info["t_total"] = time.perf_counter() - t0
        cands = []
        for x, y, v, rot in peaks:
            ne = win.px_to_ne(np.array([x + uc[0], y + uc[1]]))[0]
            cands.append(dict(ne=(float(ne[0]), float(ne[1])), score=v, rot=float(rot)))
        return cands, info
    best_s, best_r = None, None                               # CPU fallback (no CUDA): same score, slower
    ref_fft = RefFFT(R, rv)  # map-side FFTs once for all turn tries
    for rot in rotations:
        qq, mm = _turn(qc, mc, uc, rot, 1.0)
        m = match_translation(qq, mm, None, rv, Rdesc=R, ref_fft=ref_fft)
        if m is None:
            continue
        s = m["score_map"]
        if best_s is None:
            best_s, best_r = s.copy(), np.full(s.shape, rot, np.float32)
        else:
            better = s > best_s
            best_s[better], best_r[better] = s[better], rot
    info["t_total"] = time.perf_counter() - t0
    if best_s is None:
        return [], info
    cands = []
    for x, y, v in top_peaks(best_s, topk, nms_px):
        px = np.array([x + uc[0], y + uc[1]])                 # drone pixel in the map window
        ne = win.px_to_ne(px)[0]
        cands.append(dict(ne=(float(ne[0]), float(ne[1])), score=v, rot=float(best_r[y, x])))
    return cands, info


def _bands_key(frame, shape_hw, start_ne, radius_m, max_px, max_off_nadir_deg, max_bands, min_height_m, smooth_frac, band_px, pool, pool_sigma):
    """Everything the map side of _coarse_search_bands depends on besides the map and the height function (both fixed by the frame's own metadata
    row): a prepared map side is used only for exactly this key."""
    c = frame.cam
    return (tuple(int(v) for v in shape_hw), float(frame.h), tuple(float(v) for v in frame.att), int(c.width), int(c.height), float(c.fx),
            float(c.fy), float(c.cx), float(c.cy), tuple(float(v) for v in c.dist), str(c.model), tuple(float(v) for v in start_ne),
            float(radius_m), float(max_px), float(max_off_nadir_deg), int(max_bands), float(min_height_m), float(smooth_frac), float(band_px),
            int(pool), float(pool_sigma))


def bands_map_side(frame, ref_sampler, start_ne, radius_m, max_px, max_off_nadir_deg, height_fn, max_bands, min_height_m, smooth_frac, band_px,
                   pool, pool_sigma, shape_hw=None):
    """The MAP side of _coarse_search_bands: the search window, the height bands, the map features and their spectra. It never reads the frame's
    pixels: it needs the frame's camera, attitude and height, and the size of the flattened frame (shape_hw; None = worked out from the same
    footprint window flatten() uses). So it can run while the frame is still being pre-processed (serving: Locator.prepare_coarse); the lines
    are the ones _coarse_search_bands always ran, and it calls this function itself when nothing was prepared."""
    import torch
    fx = frame.cam.fx
    gsd0 = frame.h / fx
    if shape_hw is None:
        fw = footprint_window(frame.cam, frame.adapter.R_nc(*frame.att), frame.h, gsd0, max_off_nadir_deg)
        shape_hw = (fw.height, fw.width)
    key = _bands_key(frame, shape_hw, start_ne, radius_m, max_px, max_off_nadir_deg, max_bands, min_height_m, smooth_frac, band_px, pool,
                     pool_sigma)
    fp_m = max(shape_hw) * gsd0
    g_c = max(gsd0, (2 * radius_m + fp_m) / max_px)
    t0 = time.perf_counter()
    win = reference_window(frame, start_ne, g_c, radius_m, max_off_nadir_deg)
    step = max(1, int(round(30.0 / g_c)))                    # ~ the DEM grid (30 m)
    hg, xs, ys = height_grid(height_fn, win, step)
    X, Y = np.meshgrid(xs, ys)
    d = win.px_to_ne(np.column_stack([X.ravel(), Y.ravel()])) - np.asarray(start_ne, float)
    # the search area is the square start +- radius_m in north and east (the map window is that square + the
    # footprint), so the height bands cover its corners too
    inside = (np.max(np.abs(d), axis=1) <= radius_m).reshape(hg.shape)
    ok = np.isfinite(hg) & (hg >= min_height_m)
    if smooth_frac > 0:
        k = max(1, int(round(smooth_frac * fp_m / (step * g_c))))
        if k > 1:  # average only over places the drone can be above (a nearby hill must not drag heights below 0)
            v = np.where(ok, hg, 0.0).astype(np.float32)
            wv = ok.astype(np.float32)
            hs_ = cv2.blur(v, (k, k)) / np.maximum(cv2.blur(wv, (k, k)), 1e-6)
            hg = np.where(ok, hs_, hg)
    iy = np.minimum(((np.arange(win.height) + step / 2) // step).astype(int), len(ys) - 1)
    ix = np.minimum(((np.arange(win.width) + step / 2) // step).astype(int), len(xs) - 1)
    # SCALE-AWARE bands: every place may use any band within its plausible height range h*(1 +- unc) (altitude reading
    # error), bands spaced so the photo edge moves <= ~band_px/2 coarse px between them
    tpl_px = fp_m / g_c
    tol = float(np.clip(band_px / tpl_px, 0.01, 0.05))
    hv = hg[ok & inside]
    h_ref = float(np.median(hv)) if hv.size else frame.h
    unc = float(np.clip(2.5 / h_ref + 0.012, 0.02, 0.06))    # ~+-3.5% at 100 m, +-2% above ~300 m
    bands = scale_bands(hv, tol, unc, max_bands, h_ref)
    lh = np.log(np.maximum(np.where(np.isfinite(hg), hg, 1e-3), 1e-3))
    bits = np.zeros(hg.shape, np.int32)
    for b, hb in enumerate(bands):
        bits |= ((np.abs(lh - np.log(hb)) <= unc + tol + 1e-9) << b).astype(np.int32)
    bits[~ok] = 0
    band_bits = bits[iy][:, ix]
    # pooled fingerprint: fine pixel g_c/K must not be finer than the photo's pixel at the highest band
    K = max(1, min(int(pool), int(np.floor(g_c * fx / max(float(np.max(bands)), 1e-3) + 1e-6)))) if pool > 1 else 1
    if K > 1:
        R, rv = pooled_map_features(ref_sampler, win, K, pool_sigma)
        t_map = time.perf_counter() - t0        # read + features together (tile by tile)
    else:
        ref, rv = ref_sampler(win)
        t_map = time.perf_counter() - t0
        R = cfog_torch(ref, rv, as_tensor=True)
        del ref
    t_feat = time.perf_counter() - t0 - t_map
    _sync = (lambda: torch.cuda.synchronize()) if __import__("os").environ.get("PPT_PROFILE") else (lambda: None)
    _sync(); t_b = time.perf_counter()
    spec = ref_spectra_gpu(R, rv)
    del R                                                    # free the features before scoring (GPU memory)
    torch.cuda.empty_cache()
    _sync(); t_c = time.perf_counter()
    return dict(key=key, fp_m=fp_m, g_c=g_c, win=win, bands=bands, band_bits=band_bits, K=K, spec=spec, window_px=rv.shape, tol=tol, unc=unc,
                t_map=t_map, t_feat=t_feat, t_spec=t_c - t_b, t_side=t_c - t0)


def _coarse_search_bands(frame, ref_sampler, start_ne, radius_m, max_px, rotations, topk, max_off_nadir_deg,
                         height_fn, max_bands, min_height_m, smooth_frac, band_px, pool, pool_sigma, pre=None):
    """GPU coarse search with the frame scale following the ground height (see coarse_search).
    smooth_frac > 0: the height used for the frame SCALE is averaged over a box of smooth_frac x footprint size
    (the photo's scale follows the mean surface it sees); the below-ground check always uses the raw heights.
    The map side (window, height bands, map features, spectra) is bands_map_side. pre = a map side prepared earlier for this frame
    (Locator.prepare_coarse): used only when its key is exactly this call's, otherwise dropped and worked out here as before."""
    import torch
    fx = frame.cam.fx
    gsd0 = frame.h / fx
    q, qm, uav = flatten(frame, gsd0, max_off_nadir_deg)      # one flattening; each band only rescales it
    t0 = time.perf_counter()
    side = (frame, ref_sampler, start_ne, radius_m, max_px, max_off_nadir_deg, height_fn, max_bands, min_height_m, smooth_frac, band_px, pool,
            pool_sigma)
    prepared = pre is not None and pre.get("key") == _bands_key(frame, qm.shape, start_ne, radius_m, max_px, max_off_nadir_deg, max_bands,
                                                                min_height_m, smooth_frac, band_px, pool, pool_sigma) and "spec" in pre
    if pre is not None and not prepared:
        pre.clear()                                          # not this frame's geometry: free its GPU memory, work the map side out here
        torch.cuda.empty_cache()
    ms = pre if prepared else bands_map_side(*side, shape_hw=qm.shape)
    fp_m, g_c, win, bands, band_bits, K, rv_shape = ms["fp_m"], ms["g_c"], ms["win"], ms["bands"], ms["band_bits"], ms["K"], ms["window_px"]
    spec = ms.pop("spec")                                    # used once: nothing of a prepared map side outlives this call
    _sync = (lambda: torch.cuda.synchronize()) if __import__("os").environ.get("PPT_PROFILE") else (lambda: None)
    _sync(); t_a = time.perf_counter()
    tmpl = []
    fast_gpu = bool(_fast.ON.get("coarse_gpu"))
    for b, hb in enumerate([] if fast_gpu else bands):
        qc, mc, uc = shrink(q, qm, uav, (hb / fx) / (g_c / K))
        for rot in rotations:
            qq, mm = _turn(qc, mc, uc, rot, 1.0)
            if K > 1:
                Q, mm = pooled_template(qq, mm, K, pool_sigma)
                u = (np.asarray(uc, float) + 0.5) / K - 0.5     # drone pixel in coarse cells
            else:
                Q, u = features(qq, mm), uc
            qmf = mm.astype(np.float32)
            Qz = (Q - Q[mm].mean(0)) * qmf[..., None] if mm.any() else Q
            tmpl.append((Qz, qmf, (rot, float(hb)), (int(round(u[0])), int(round(u[1]))), b))
    if fast_gpu:
        tmpl = templates_gpu(q, qm, uav, bands, fx, g_c, K, rotations, pool_sigma)
    _sync(); t_b = time.perf_counter()
    score, tag = (score_map_gpu_t if fast_gpu else score_map_gpu)(spec, tmpl, band_bits=band_bits)
    del spec
    _sync(); t_d = time.perf_counter()
    nms_px = max(3, int(round(max(150.0, fp_m / 3) / g_c)))
    peaks = peaks_gpu(score, topk, nms_px)
    cands = []
    for x, y, v in peaks:
        rot, hb = tmpl[int(tag[y, x])][2]
        ne = win.px_to_ne(np.array([float(x), float(y)]))[0]
        cands.append(dict(ne=(float(ne[0]), float(ne[1])), score=v, rot=float(rot), band_h=hb))
    del score, tag
    torch.cuda.empty_cache()
    # t_total: the coarse search's own work, wherever its map side ran (a prepared one ran before this call, next to the frame's pre-processing)
    info = dict(coarse_gsd=g_c, frame_px=qm.shape, window_px=rv_shape, footprint_m=fp_m, t_map=ms["t_map"], t_feat=ms["t_feat"],
                bands_h=[round(float(b), 1) for b in bands], t_total=time.perf_counter() - t0 + (ms["t_side"] if prepared else 0.0), pool=K,
                tol=round(ms["tol"], 4), unc=round(ms["unc"], 4), t_tmpl=t_b - t_a, t_spec=ms["t_spec"], t_score=t_d - t_b,
                n_tmpl=len(tmpl), map_side_prepared=bool(prepared))
    return cands, info


# ----------------------------------------------------------------------------- precise checks + winner
LEGACY_RECHECK_MARGIN = 0.03   # the old margin; no longer used by the pipeline (every rule uses RECHECK_MARGIN, 29 Nov 2026)
RECHECK_MARGIN = 0.0      # 29 Nov 2026 (was 0.03): the re-check moves the answer to any clearly different spot that
#                           scores higher than the winner and passes the score bar + crop test (no extra margin)


def recheck_decision(win_score, rc_score, dist_m, near_m, rc_crop_m, min_score, crop_lim_m, margin=RECHECK_MARGIN):
    """Decision of the re-check around the winner. rc_* = best spot of the wide (+-250 m) search centred on the
    winner, dist_m = its distance from the winner. Returns (action, can_move):
      'failed'    the wide search gave nothing -> keep the winner;
      'confirmed' its best is the winner itself (within near_m) or nothing farther scores higher -> keep;
      'moved'     a clearly different spot scores higher AND passes min_score, the crop limit and beats the winner by
                  >= margin -> answer that spot;
      'kept'      a different spot scores higher but does not pass -> keep the winner."""
    if not (np.isfinite(rc_score) and np.isfinite(dist_m)):
        return "failed", False
    if dist_m <= near_m or not rc_score > win_score:
        return "confirmed", False
    can = bool(rc_score >= min_score and np.isfinite(rc_crop_m) and rc_crop_m <= crop_lim_m
               and rc_score - win_score >= margin)
    return ("moved", True) if can else ("kept", False)


def _recheck(b, recheck_m, frame_fn, ref_sampler, info, max_off_nadir_deg, rotations, scales, try_search, lim,
             min_score, margin=RECHECK_MARGIN):
    """+-recheck_m precise search centred on the winner b -> the winner to answer (b itself or a moved spot)."""
    from ..scoring import ps_sigma
    tr = time.perf_counter()
    info["recheck_winner_score"] = float(b["fine_score"])
    wne = np.asarray(b["est"], float)
    Fr = frame_fn(tuple(wne))
    d = localize_dense(Fr, ref_sampler, tuple(wne), Fr.h / Fr.cam.fx, search_m=float(recheck_m),
                       max_off_nadir_deg=max_off_nadir_deg, crop_test=False, crop_later=True, rotations=rotations,
                       scales=tuple(scales), feat=features, try_search=try_search)
    ok = bool(d.get("success"))
    rc_ne = np.array([d.get("est_n", np.nan), d.get("est_e", np.nan)], float)
    rc_score = float(d.get("dense_score", np.nan)) if ok else np.nan
    dist = float(np.hypot(*(rc_ne - wne))) if ok else np.nan
    near = max(2.0 * float(ps_sigma(Fr.h, Fr.cam.fx)), lim)
    rc_crop = np.nan
    if ok and dist > near and rc_score > b["fine_score"]:      # crop test only when the spot could matter
        rc_crop = float(crop_from_state(d).get("crop_max_m", np.inf))
    d.pop("_crop_args", None)
    action, can = recheck_decision(float(b["fine_score"]), rc_score, dist, near, rc_crop, min_score, lim, margin)
    info.update(recheck_score=rc_score, recheck_dist_m=dist, recheck_ne=(float(rc_ne[0]), float(rc_ne[1])),
                recheck_crop_m=rc_crop, recheck_near_m=near, recheck_action=action, recheck_would_move=can,
                recheck_ms=(time.perf_counter() - tr) * 1000)
    if action == "moved":
        return dict(ne=(float(rc_ne[0]), float(rc_ne[1])), est=(float(rc_ne[0]), float(rc_ne[1])), fine_score=rc_score,
                    crop_max_m=rc_crop, band_h=b.get("band_h", np.nan), source="recheck",
                    turn_rot=float(d.get("dense_rot", np.nan)))
    return b


def _coarse_frame(frame_fn, start_ne, min_height_m):
    """The frame of the coarse pass: the height above the ground at the start point, or the raw altitude when the start point is on high ground."""
    F0 = frame_fn(start_ne)
    if not np.isfinite(F0.h) or F0.h < min_height_m:  # start point on high ground: raw altitude for the coarse pass
        F0 = frame_fn(None)
    return F0


def area_coarse_map_side(frame_fn, ref_sampler, start_ne, radius_m, topk=4, max_px=5000, coarse_rotations=AREA_COARSE_ROTATIONS,
                         max_off_nadir_deg=60.0, min_height_m=20.0, max_bands=4, smooth_frac=0.5, band_px=4.0, pool=1,
                         pool_sigma=3.0, height_fn=None):
    """The map side of area_coarse for a frame whose pixels are not ready yet (same arguments; frame_fn may carry a blank image of the frame's
    size, only its geometry is read). Returns what area_coarse takes as `pre`, or None where the coarse search has no separate map side (no
    DEM, or no GPU): area_coarse then does everything itself, as it does without `pre`."""
    try:
        from ..device import device
        on_gpu = device() == "cuda"
    except Exception:
        on_gpu = False
    if height_fn is None or not on_gpu:
        return None
    return bands_map_side(_coarse_frame(frame_fn, start_ne, min_height_m), ref_sampler, start_ne, radius_m, max_px, max_off_nadir_deg,
                          height_fn, max_bands, min_height_m, smooth_frac, band_px, pool, pool_sigma)


def area_coarse(frame_fn, ref_sampler, start_ne, radius_m, topk=4, max_px=5000, coarse_rotations=AREA_COARSE_ROTATIONS,
                max_off_nadir_deg=60.0, min_height_m=20.0, max_bands=4, smooth_frac=0.5, band_px=4.0, pool=1,
                pool_sigma=3.0, height_fn=None, pre=None):
    """Step 1, coarse search. frame_fn(ne) -> Frame flattened with the ground height at map-frame position ne (DEM);
    frame_fn(None) -> Frame with the raw altitude. Returns (candidates, info): max(topk, 2) peaks (so the refusal rule
    always has s1 and s2), in coarse-score order; only the first topk get the precise check (area_fine).
    pre = area_coarse_map_side's result for this frame (optional; the answer is the same with or without it)."""
    F0 = _coarse_frame(frame_fn, start_ne, min_height_m)
    cands, info = coarse_search(F0, ref_sampler, start_ne, radius_m, max_px, tuple(coarse_rotations), max(int(topk), 2),
                                max_off_nadir_deg=max_off_nadir_deg, height_fn=height_fn, max_bands=max_bands,
                                min_height_m=min_height_m, smooth_frac=smooth_frac, band_px=band_px, pool=pool,
                                pool_sigma=pool_sigma, pre=pre)
    info["_F0"] = F0
    return cands, info


def _winner_log(b, cands):
    """Observability: which candidate won (coarse rank, 0-based; -1 = a spot moved to by the re-check) and its numbers."""
    rank = next((i for i, c in enumerate(cands) if c is b), -1)
    est = b.get("est", (np.nan, np.nan))
    return dict(coarse_rank=rank, source=b.get("source", "candidate"), coarse_score=float(b.get("score", np.nan)),
                fine_score=float(b.get("fine_score", np.nan)), crop_max_m=float(b.get("crop_max_m", np.nan)),
                est=(float(est[0]), float(est[1])), fine_rot=float(b.get("fine_rot", np.nan)),
                turn_rot=float(b.get("turn_rot", np.nan)))


def area_fine(cands, info, frame_fn, ref_sampler, topk=4, rotations=FINE_ROTATIONS, try_search="c2f", scales=(1.0,),
              min_score=0.10, crop_sigma=0.5, crop_px=4.0, max_off_nadir_deg=60.0, min_height_m=20.0, recheck_m=250.0,
              refine=True, ground_z_fn=None, fine_search_m=None, crop_max_m=None, recheck_margin=RECHECK_MARGIN,
              window_formula=False, winner="checked"):
    """Steps 2-3: precise check of the first topk candidates (coarse order), winner by the COARSE score, re-check,
    refinement.
    winner="rank1" (the pipeline, every refusal rule, 29 Nov 2026): NO re-ranking. The winner is coarse rank 1 (the first candidate in
    coarse order that is not below ground); only it gets the precise check (+-fine_m), which is accepted without the score
    bar or crop test (failed match -> the coarse peak position, fine score -inf). The +-recheck_m re-check then ALWAYS runs
    around it (guarded move: recheck_decision), then the tilt + position refinement. decided_by "rank1".
    winner="checked" (default of this function; the old pipeline, kept for tests and experiments): the behaviour below.
    window_formula=True: the old window max(60, 3 x coarse cell + 30) m (not used by the pipeline).
    Precise check of a candidate: localize_dense in a +-fine_m window (fine_m = FINE_WINDOW_M = 60 m, 11 turns -10..10
    deg in 2 deg steps) with the ground height at that candidate -> its position, fine score and (lazily) its 4-part crop spread.
    Winner (coarse rank, 24 Nov 2026): the highest coarse score among the candidates with fine score >= min_score and
    crop spread <= lim = max(crop_sigma x PS sigma, crop_px photo pixels); since candidates are checked in coarse order,
    that is the first one that passes, so the crop test runs only until one passes. If none passes: the highest
    coarse score among the matched candidates (decided_by "no_pass"). Why coarse: on Rajasthan the coarse score ranks
    the true spot first on 93% of frames, the fine score on 85%, and the fine score was never right where the coarse
    one was wrong.
    Re-check (only when one passed): +-recheck_m precise search centred on the winner; a clearly better spot that
    passes moves the answer (see recheck_decision). Refinement: tilt + position of the winner from its block matches,
    with the DEM terrain (ground_z_fn), accepted only within fine_m.
    fine_search_m / crop_max_m: fixed fine window / crop limit instead of the formulas (tests only).
    Returns dict(success, est_n, est_e, dense_score, crop_max_m, decided_by, candidates (the checked ones), info)."""
    from ..scoring import ps_sigma
    if winner not in ("checked", "rank1"):
        raise ValueError(f"winner must be 'checked' or 'rank1', got {winner!r}")
    t0 = time.perf_counter()
    F0 = info.get("_F0") or frame_fn(None)
    # window_formula=True (old pipeline): the old window max(60, 3 x coarse cell + 30) m instead of the fixed 60 m
    fine_m = fine_search_m if fine_search_m else (max(60.0, 3 * info.get("coarse_gsd", 5.0) + 30.0) if window_formula
                                                   else FINE_WINDOW_M)
    # crop limit: crop_sigma x PS sigma, but at least crop_px photo pixels (the crop parts of a high-altitude photo
    # disagree by a few of its ~5-15 m pixels even when right)
    lim = crop_max_m if crop_max_m is not None else max(crop_sigma * float(ps_sigma(F0.h, F0.cam.fx)),
                                                        crop_px * F0.h / F0.cam.fx)

    def _passes(c):
        return c["fine_ok"] and c["fine_score"] >= min_score and c["crop_max_m"] <= lim

    rank1 = winner == "rank1"
    results = []
    for c in cands[:int(topk)]:
        Fc = frame_fn(c["ne"])
        if not np.isfinite(Fc.h) or Fc.h < min_height_m:
            # the ground at this candidate would be (almost) above the drone: physically impossible -> drop it
            c.update(fine_ok=False, fine_score=np.nan, crop_max_m=np.inf, est=(np.nan, np.nan), dropped="below_ground")
            results.append(c)
            continue
        d = localize_dense(Fc, ref_sampler, c["ne"], Fc.h / Fc.cam.fx, search_m=fine_m,
                           max_off_nadir_deg=max_off_nadir_deg, crop_test=False, crop_later=True, rotations=rotations,
                           scales=tuple(scales), feat=features, try_search=try_search,
                           keep_state=bool(_fast.ON.get("reuse_refine") and rank1))
        c.update(fine_ok=bool(d.get("success")), fine_score=d.get("dense_score", np.nan),
                 crop_max_m=d.get("crop_max_m", np.inf), est=(d.get("est_n", np.nan), d.get("est_e", np.nan)),
                 fine_rot=d.get("dense_rot", np.nan), fine_scale=d.get("dense_scale", np.nan),
                 # observability: peak / second ratio, second peak score and every turn try [rot, scale, score, ...]
                 fine_ratio=d.get("dense_ratio", np.nan), fine_second=d.get("dense_second", np.nan),
                 fine_tries=d.get("dense_tries", []), fine_h=float(Fc.h))
        results.append(c)
        if rank1:
            # the winner is this candidate whatever its precise result; a failed match keeps the coarse peak position
            # (fine score -inf, so the re-check can still move it). Its crop spread is measured in the refinement step.
            if not (c["fine_ok"] and np.isfinite(c["fine_score"])):
                c.update(est=(float(c["ne"][0]), float(c["ne"][1])), fine_score=-np.inf, fine_rot=np.nan,
                         fine_scale=np.nan)
            d.pop("_crop_args", None)
            if "_state" in d:
                c["_d"] = d                        # FAST reuse_refine: the precise check's answer + its window / features
            break
        # lazy crop test: only the first candidate (coarse order) that passes the score bar while no earlier one passes
        # can still win, so only it needs the (costly) test
        if (c["fine_ok"] and np.isfinite(c["fine_score"]) and c["fine_score"] >= min_score
                and not any(_passes(x) for x in results[:-1])):
            c["crop_max_m"] = crop_from_state(d).get("crop_max_m", np.inf)
        d.pop("_crop_args", None)
    out = dict(success=False, candidates=results, info=info, fine_search_m=fine_m, crop_limit_m=lim)
    if rank1:
        # winner = the checked candidate (the last result, unless every candidate was dropped as below ground)
        if not results or "dropped" in results[-1]:
            out["decided_by"] = "no_estimate"
            out["info"]["t_fine"] = time.perf_counter() - t0
            return out
        b = results[-1]
        out["decided_by"] = "rank1"
        info["winner_pre_recheck"] = _winner_log(b, cands)
        if recheck_m:   # always, centred on the winner; moves only to a higher spot passing the bar + crop test
            b = _recheck(b, recheck_m, frame_fn, ref_sampler, info, max_off_nadir_deg, rotations, scales, try_search,
                         lim, min_score, recheck_margin)
    else:
        passing = [c for c in results if _passes(c)]
        fin = [c for c in results if c.get("fine_ok") and np.isfinite(c.get("fine_score", np.nan))]
        pool = passing or fin
        if not pool:
            out["decided_by"] = "no_estimate"
            out["info"]["t_fine"] = time.perf_counter() - t0
            return out
        # highest coarse score (ties: the first one = the better coarse rank)
        b = max(pool, key=lambda c: float(c["score"]) if np.isfinite(c.get("score", np.nan)) else -np.inf)
        out["decided_by"] = "coarse" if passing else "no_pass"
        info["winner_pre_recheck"] = _winner_log(b, cands)
        if passing and recheck_m:
            b = _recheck(b, recheck_m, frame_fn, ref_sampler, info, max_off_nadir_deg, rotations, scales, try_search,
                         lim, min_score, recheck_margin)
    info["winner_final"] = _winner_log(b, cands)
    est = b["est"]
    need_crop = not np.isfinite(b.get("crop_max_m", np.inf))   # lazy crop: not measured for this candidate yet
    if refine or need_crop:  # tilt + position refinement for the winner only (+ its crop test if still missing)
        Fb = frame_fn(b["ne"])
        # same window + frame as the winner's precise check -> its best turn/scale try wins again: try only that one
        # (identical answer). A re-check winner: full turn walk.
        wr, ws = b.get("fine_rot", np.nan), b.get("fine_scale", np.nan)
        same = np.isfinite(wr) and np.isfinite(ws)
        if same and "_d" in b and rank1:
            # FAST reuse_refine: the window, flattened frame and features of the winner's precise check are still
            # here (the re-check did not move it) -> same numbers as the one-try localize_dense below, nothing re-read
            d = finish_from_state(b["_d"], crop=bool(need_crop), refine=bool(refine), ground_z_fn=ground_z_fn)
        else:
            d = localize_dense(Fb, ref_sampler, b["ne"], Fb.h / Fb.cam.fx, search_m=fine_m,
                               max_off_nadir_deg=max_off_nadir_deg, rotations=(float(wr),) if same else rotations,
                               scales=(float(ws),) if same else tuple(scales), crop_test=bool(need_crop),
                               feat=features, refine=bool(refine), try_search=try_search, ground_z_fn=ground_z_fn)
        shift = float(np.hypot(d["est_n"] - est[0], d["est_e"] - est[1])) if d.get("success") else np.nan
        accepted = bool(d.get("success")) and shift <= fine_m
        # observability: what the refinement saw and did (est before = the winner's precise / re-check position)
        info["refine"] = dict(ran=True, success=bool(d.get("success")), accepted=accepted, shift_m=shift,
                              est_before=(float(est[0]), float(est[1])),
                              est_after=(float(d.get("est_n", np.nan)), float(d.get("est_e", np.nan))),
                              est_ppt=(float(d.get("est_ppt_n", np.nan)), float(d.get("est_ppt_e", np.nan))),
                              refined=bool(d.get("refined", False)), n_blocks=d.get("n_blocks", 0),
                              dev_deg=d.get("refine_dev_deg", np.nan), rms_px=d.get("refine_rms_px", np.nan),
                              rms_fixed_px=d.get("refine_rms_fixed_px", np.nan), refined_h=d.get("refined_h", np.nan),
                              score=d.get("dense_score", np.nan), rot=d.get("dense_rot", np.nan), h=float(Fb.h),
                              crop_measured=bool(need_crop))
        if accepted:
            if refine:
                est = (d["est_n"], d["est_e"])
                out["refined"] = bool(d.get("refined", False))
            if need_crop:
                b["crop_max_m"] = d.get("crop_max_m", np.inf)
    fs = float(b.get("fine_score", np.nan))
    out.update(success=True, est_n=est[0], est_e=est[1], dense_score=fs if np.isfinite(fs) else np.nan,
               crop_max_m=b["crop_max_m"], stage="area")
    out["info"]["t_fine"] = time.perf_counter() - t0
    return out


def area_localize(frame_fn, ref_sampler, start_ne, radius_m, topk=4, max_px=5000, coarse_rotations=AREA_COARSE_ROTATIONS,
                  rotations=FINE_ROTATIONS, try_search="c2f", scales=(1.0,), min_score=0.10, crop_sigma=0.5,
                  crop_px=4.0, max_off_nadir_deg=60.0, min_height_m=20.0, max_bands=4, smooth_frac=0.5, band_px=4.0,
                  pool=1, pool_sigma=3.0, recheck_m=250.0, refine=True, height_fn=None, ground_z_fn=None,
                  fine_search_m=None, crop_max_m=None, winner="checked"):
    """area_coarse + area_fine in one call (no refusal rule; ppt.search.locate applies it between the two)."""
    cands, info = area_coarse(frame_fn, ref_sampler, start_ne, radius_m, topk, max_px, coarse_rotations,
                              max_off_nadir_deg, min_height_m, max_bands, smooth_frac, band_px, pool, pool_sigma,
                              height_fn)
    return area_fine(cands, info, frame_fn, ref_sampler, topk, rotations, try_search, scales, min_score, crop_sigma,
                     crop_px, max_off_nadir_deg, min_height_m, recheck_m, refine, ground_z_fn, fine_search_m, crop_max_m,
                     winner=winner)
