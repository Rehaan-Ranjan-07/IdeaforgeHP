"""Whole-area search: find the drone when the start point can be kilometres off (PS: "rough position
within 5 km").

Plan (all after PPT flattening, so direction and scale are known):
  1. COARSE: shrink the flattened frame and a map window covering the whole search disc to a coarse pixel
     size (so the window fits in ~max_px pixels), slide the frame over it with the CFOG edge-direction
     score (ppt/dense.py) for a few small turns, and keep the top-K separated peaks.
  2. FINE: for every candidate (our top-K peaks, plus optional candidates from another method, e.g. the
     teammate's DINOv2 retrieval), re-flatten with the ground height at that candidate (DEM) and run the
     precise whole-picture search (localize_dense) in a small window with the crop test.
  3. DECIDE: best candidate that passes the safety rule (score >= min_score AND crop spread <= crop_max_m),
     else "no match".
Works standalone; `extra_candidates_ne` is the optional plug-in point for other candidate generators.
"""
from __future__ import annotations

import time
from dataclasses import replace

import cv2
import numpy as np

from .dense import RefFFT, _turn, cfog, match_translation
from .pipeline import Frame, crop_from_state, localize_dense, reference_window
from .rectify import footprint_window, rectify


# ----------------------------------------------------------------------------- GPU edge-direction features
def _gauss1d(sigma):
    r = max(1, int(round(4 * sigma)))           # OpenCV uses ~8 sigma + 1 taps for float images
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def cfog_torch(img, mask=None, n_orient: int = 9, sigma_grad: float = 1.0, sigma_space: float = 2.5,
               as_tensor: bool = False):
    """Same features as ppt.dense.cfog, computed with torch (GPU if available). Returns numpy (H, W, C), or a
    torch tensor (H, W, C) left on the device when as_tensor=True (saves a big copy for whole-area searches)."""
    import torch
    import torch.nn.functional as F
    from .match import device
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

    with torch.no_grad():
        t = blur(t, sigma_grad)
        sob = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev)
        tp = F.pad(t, (1, 1, 1, 1), mode="reflect")
        gx = F.conv2d(tp, sob.view(1, 1, 3, 3))
        gy = F.conv2d(tp, sob.t().contiguous().view(1, 1, 3, 3))
        th = torch.arange(n_orient, device=dev, dtype=torch.float32) * np.pi / n_orient
        ch = (gx * torch.cos(th).view(1, -1, 1, 1) + gy * torch.sin(th).view(1, -1, 1, 1)).abs()
        ch = blur(ch, sigma_space)
        ch = 0.25 * torch.roll(ch, 1, 1) + 0.5 * ch + 0.25 * torch.roll(ch, -1, 1)
        nrm = torch.linalg.vector_norm(ch, dim=1, keepdim=True)
        from . import dense as _dense
        eps = 0.0
        if _dense.CFOG_EPS_REL > 0:
            mt = torch.from_numpy(mask).to(dev)[None, None] if mask is not None else None
            eps = _dense.CFOG_EPS_REL * float(torch.median(nrm[mt] if mt is not None and mt.any() else nrm))
        ch = ch / (nrm + eps + 1e-6)
        if mask is not None:
            ch = ch * torch.from_numpy(mask).to(dev)[None, None].float()
        if as_tensor:
            return ch[0].permute(1, 2, 0)
        out = ch[0].permute(1, 2, 0).contiguous().cpu().numpy()
    return out


def features(img, mask=None, n_orient: int = 9, sigma_grad: float = 1.0, sigma_space: float = 2.5):
    """CFOG features, on the GPU when torch + CUDA are available, else OpenCV on the CPU (identical output)."""
    try:
        from .match import device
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
    from .rectify import Window
    H, W = win.height, win.width
    from .match import device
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
    from .match import device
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
    from .match import device
    dev = device()
    H, W = rmask.shape
    rm = torch.from_numpy(np.ascontiguousarray(rmask, np.float32)).to(dev)
    Rt = torch.from_numpy(np.ascontiguousarray(R, np.float32)).to(dev) if isinstance(R, np.ndarray) else R
    n = rm.sum().clamp(min=1)
    from .dense import fast_len
    P = (fast_len(H), fast_len(W))         # FFT size: zero-padded to 2/3/5/7 factors (awkward sizes were up to 7x slower)
    FR, E = [], torch.zeros((H, W), device=dev)
    for c in range(Rt.shape[-1]):
        x = Rt[..., c]
        x = (x - (x * rm).sum() / n) * rm
        E += x * x
        FR.append(torch.fft.rfft2(x, s=P))
        del x
    out = dict(FR=FR, FE=torch.fft.rfft2(E, s=P), FM=torch.fft.rfft2(rm, s=P), H=H, W=W, P=P)
    del E, rm
    return out


def _rfft2_small(x, H, W):
    """rfft2 of a small (h, w) array zero-padded to (H, W): row FFTs only over the h non-zero rows, then the column
    FFTs (= torch.fft.rfft2(x, s=(H, W)), ~30% cheaper for templates much smaller than the map)."""
    import torch
    return torch.fft.fft(torch.fft.rfft(x, n=W, dim=1), n=H, dim=0)


def score_map_gpu(spec, templates, band_map=None, min_overlap=0.85, band_bits=None):
    """Score every template against the map spectra -> (score, tag_idx) in DRONE-PIXEL coordinates of the map
    window: score[y, x] = best score with the drone at window pixel (x, y). With band_map (H, W ints, -1 =
    impossible), template j only scores where band_map == its band (the frame scale fits the ground height there).
    templates: list of (Qz (h, w, C), qm (h, w), tag, (ux, uy) int drone pixel in the template, band).
    band_bits (H, W int32): alternative to band_map - bit b set where band b may score (a place can accept several
    neighbouring scales).
    Speed (2026-11-10, same numbers up to float rounding): the channel sum is accumulated in place (addcmul) against
    conj(map spectra) computed once per photo, each band's 'may not score here' mask is built once (not per template),
    and only the template's own placement area of the best-score map is updated (no full-size temporaries)."""
    import torch
    from .match import device
    dev = device()
    H, W = spec["H"], spec["W"]
    HP, WP = spec.get("P", (H, W))        # FFT size (padded); the valid part / map size stays H x W
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev)  # noqa: E731
    bm = None if band_map is None else torch.from_numpy(np.ascontiguousarray(band_map, np.int16)).to(dev)
    bb = None if band_bits is None else torch.from_numpy(np.ascontiguousarray(band_bits, np.int32)).to(dev)
    band_off = {}                          # band -> bool map "this band may NOT score here" (built once per band)

    def _off(band):
        if band not in band_off:
            band_off[band] = (bm != band) if bm is not None else (((bb >> int(band)) & 1) == 0)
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
        if bm is not None or bb is not None:
            S = S.masked_fill(_off(band)[ys, xs], -1.0)
        reg = best[ys, xs]
        upd = S > reg
        reg.copy_(torch.where(upd, S, reg))
        best_tag[ys, xs].masked_fill_(upd, j)
        del sc, S, upd
    return best, best_tag


def coarse_map_gpu(R, rmask, templates, band_map=None, min_overlap=0.85):
    """ref_spectra_gpu + score_map_gpu in one call."""
    return score_map_gpu(ref_spectra_gpu(R, rmask), templates, band_map, min_overlap)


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


def height_bands(h, tol=0.04, max_bands=4, cover=0.97):
    """A few flying heights (above ground) that cover most samples h within +-tol (relative): greedy, densest
    first. Flat search area -> one band."""
    lh = np.log(np.asarray(h, float))
    lh = lh[np.isfinite(lh)]
    if lh.size == 0:
        return np.array([])
    rem = np.sort(lh)
    centres = []
    while rem.size > (1 - cover) * lh.size and len(centres) < max_bands:
        j = np.searchsorted(rem, rem + 2 * tol, side="right")
        k = int(np.argmax(j - np.arange(rem.size)))
        c = float(np.median(rem[k:j[k]]))
        centres.append(c)
        rem = rem[np.abs(rem - c) > tol]
    return np.exp(np.array(centres))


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


# ----------------------------------------------------------------------------- coarse + fine
def coarse_search(frame, ref_sampler, start_ne, radius_m, max_px=2500, rotations=(-3, -1.5, 0, 1.5, 3),
                  topk=8, nms_m=None, max_off_nadir_deg=60.0, min_coarse_gsd=0.0, height_fn=None, band_tol=0.0,
                  max_bands=6, min_height_m=20.0, smooth_frac=0.5, scale_unc=None, band_px=4.0, pool=1,
                  pool_sigma=3.0, feat_sampler=None, **cfog_kw):
    """Slide the (shrunk) flattened frame over the whole search disc. Returns (candidates, info):
    candidates = list of dict(ne=(n, e), score, rot) sorted by score (map frame metres).
    height_fn(ne (N, 2) map-frame metres) -> flying height above the ground there (N,), e.g. from the DEM. If given,
    the frame scale follows the ground height everywhere in the disc (a few height bands, each scoring only where
    it fits; places where the drone would be below ground are skipped) instead of trusting the ground height at
    the start point, which can be a hill or a roof kilometres away.
    pool=K > 1 (GPU + height_fn only): pooled fingerprint (see pooled_map_features); K is capped so the fine pixel
    is never finer than the photo's own pixel (no effect above ~250 m with the 2 m grid).
    feat_sampler: optional precomputed pooled map features (ppt/featmap.py FeatureMap.sampler(frame)); used when
    pool > 1 and the coarse cell fits (then the coarse cell = the feature map's cell), else features are live."""
    if height_fn is not None:
        try:
            from .match import device
            gpu = device() == "cuda"
        except Exception:
            gpu = False
        if gpu:
            return _coarse_search_bands(frame, ref_sampler, start_ne, radius_m, max_px, rotations, topk, nms_m,
                                        max_off_nadir_deg, min_coarse_gsd, height_fn, band_tol, max_bands,
                                        min_height_m, smooth_frac, scale_unc, band_px, pool=pool,
                                        pool_sigma=pool_sigma, feat_sampler=feat_sampler, **cfog_kw)
    gsd0 = frame.h / frame.cam.fx
    q, qm, uav = flatten(frame, gsd0, max_off_nadir_deg)
    fp_m = max(qm.shape) * gsd0                                   # rough footprint size
    g_c = max(gsd0, (2 * radius_m + fp_m) / max_px, min_coarse_gsd)
    qc, mc, uc = shrink(q, qm, uav, gsd0 / g_c)
    t0 = time.perf_counter()
    win = reference_window(frame, start_ne, g_c, radius_m, max_off_nadir_deg)
    ref, rv = ref_sampler(win)
    t_map = time.perf_counter() - t0
    try:
        from .match import device
        on_gpu = device() == "cuda"
    except Exception:
        on_gpu = False
    R = cfog_torch(ref, rv, as_tensor=True, **cfog_kw) if on_gpu else features(ref, rv, **cfog_kw)
    del ref
    t_feat = time.perf_counter() - t0 - t_map
    info = dict(coarse_gsd=g_c, frame_px=mc.shape, window_px=rv.shape, footprint_m=fp_m, t_map=t_map, t_feat=t_feat)
    nms_px = max(3, int(round((nms_m if nms_m else max(150.0, fp_m / 3)) / g_c)))
    if on_gpu:  # fast path: everything on the GPU, only the peaks come back
        tmpl = []
        for rot in rotations:
            qq, mm = _turn(qc, mc, uc, rot, 1.0)
            Q = features(qq, mm, **cfog_kw)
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
    best_s, best_r = None, None
    ref_fft = RefFFT(R, rv)  # map-side FFTs once for all turn tries
    for rot in rotations:
        qq, mm = _turn(qc, mc, uc, rot, 1.0)
        m = match_translation(qq, mm, None, rv, Rdesc=R, ref_fft=ref_fft, **cfog_kw)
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


def _coarse_search_bands(frame, ref_sampler, start_ne, radius_m, max_px, rotations, topk, nms_m, max_off_nadir_deg,
                         min_coarse_gsd, height_fn, band_tol, max_bands, min_height_m, smooth_frac=0.0,
                         scale_unc=None, band_px=4.0, pool=1, pool_sigma=3.0, feat_sampler=None, **cfog_kw):
    """GPU coarse search with the frame scale following the ground height (see coarse_search).
    smooth_frac > 0: the height used for the frame SCALE is averaged over a box of smooth_frac x footprint size
    (the photo's scale follows the mean surface it sees, not single roofs in the surface model); the below-ground
    check always uses the raw heights."""
    import torch
    fx = frame.cam.fx
    gsd0 = frame.h / fx
    q, qm, uav = flatten(frame, gsd0, max_off_nadir_deg)      # one flattening; each band only rescales it
    fp_m = max(qm.shape) * gsd0
    g_c = max(gsd0, (2 * radius_m + fp_m) / max_px, min_coarse_gsd)
    use_fm = feat_sampler is not None and pool > 1 and g_c <= 1.1 * feat_sampler.cell
    if use_fm:                                               # precomputed map features: their cell, K, smoothing
        g_c, pool, pool_sigma = feat_sampler.cell, feat_sampler.K, feat_sampler.sigma
    t0 = time.perf_counter()
    win = reference_window(frame, start_ne, g_c, radius_m, max_off_nadir_deg)
    step = max(1, int(round(30.0 / g_c)))                    # ~ the DEM grid (30 m)
    hg, xs, ys = height_grid(height_fn, win, step)
    X, Y = np.meshgrid(xs, ys)
    d = win.px_to_ne(np.column_stack([X.ravel(), Y.ravel()])) - np.asarray(start_ne, float)
    inside = (np.hypot(d[:, 0], d[:, 1]) <= radius_m).reshape(hg.shape)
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
    band_map = band_bits = None
    if scale_unc is None or scale_unc >= 0:
        # SCALE-AWARE bands: every place may use any band within its plausible height range h*(1 +- unc) (altitude
        # reading + calibration error), bands spaced so the photo edge moves <= ~band_px/2 coarse px between them
        tpl_px = fp_m / g_c
        tol = band_tol if band_tol else float(np.clip(band_px / tpl_px, 0.01, 0.05))
        hv = hg[ok & inside]
        h_ref = float(np.median(hv)) if hv.size else frame.h
        # auto: ~+-3.5% at 100 m, +-2% above ~300 m (per-frame best scale scatter on the dev set, a6_scale_tolerance;
        # fixed-rule area score at 100-150 m: unc 3.5% 0.64-0.67 > 5% 0.61-0.64 > one band per place 0.58-0.61)
        unc = scale_unc if scale_unc is not None else float(np.clip(2.5 / h_ref + 0.012, 0.02, 0.06))
        bands = scale_bands(hv, tol, unc, max_bands, h_ref)
        lh = np.log(np.maximum(np.where(np.isfinite(hg), hg, 1e-3), 1e-3))
        bits = np.zeros(hg.shape, np.int32)
        for b, hb in enumerate(bands):
            bits |= ((np.abs(lh - np.log(hb)) <= unc + tol + 1e-9) << b).astype(np.int32)
        bits[~ok] = 0
        band_bits = bits[iy][:, ix]
        band_info = dict(tol=round(tol, 4), unc=round(unc, 4))
    else:  # legacy: one band per place (nearest), +-band_tol
        bands = height_bands(hg[ok & inside], band_tol or 0.04, max_bands)
        if len(bands) == 0:
            bands = np.array([frame.h])
            ok = np.ones_like(ok)
        idx = np.argmin(np.abs(np.log(np.maximum(hg, 1e-3))[..., None] - np.log(bands)[None, None]), -1).astype(np.int16)
        idx[~ok] = -1
        band_map = idx[iy][:, ix] if len(bands) > 1 or (~ok).any() else None
        band_info = dict(tol=band_tol)
    # pooled fingerprint: fine pixel g_c/K must not be finer than the photo's pixel at the highest band
    K = max(1, min(int(pool), int(np.floor(g_c * fx / max(float(np.max(bands)), 1e-3) + 1e-6)))) if pool > 1 else 1
    src = "live"
    if K > 1 and use_fm and K == feat_sampler.K:
        R, rv = feat_sampler(win)
        t_map, src = time.perf_counter() - t0, "featmap"
    elif K > 1:
        R, rv = pooled_map_features(ref_sampler, win, K, pool_sigma)
        t_map = time.perf_counter() - t0        # read + features together (tile by tile)
    else:
        ref, rv = ref_sampler(win)
        t_map = time.perf_counter() - t0
        R = cfog_torch(ref, rv, as_tensor=True, **cfog_kw)
        del ref
    t_feat = time.perf_counter() - t0 - t_map
    tmpl = []
    for b, hb in enumerate(bands):
        qc, mc, uc = shrink(q, qm, uav, (hb / fx) / (g_c / K))
        for rot in rotations:
            qq, mm = _turn(qc, mc, uc, rot, 1.0)
            if K > 1:
                Q, mm = pooled_template(qq, mm, K, pool_sigma)
                u = (np.asarray(uc, float) + 0.5) / K - 0.5     # drone pixel in coarse cells
            else:
                Q, u = features(qq, mm, **cfog_kw), uc
            qmf = mm.astype(np.float32)
            Qz = (Q - Q[mm].mean(0)) * qmf[..., None] if mm.any() else Q
            tmpl.append((Qz, qmf, (rot, float(hb)), (int(round(u[0])), int(round(u[1]))), b))
    spec = ref_spectra_gpu(R, rv)
    del R                                                    # free the features before scoring (GPU memory)
    torch.cuda.empty_cache()
    score, tag = score_map_gpu(spec, tmpl, band_map, band_bits=band_bits)
    del spec
    nms_px = max(3, int(round((nms_m if nms_m else max(150.0, fp_m / 3)) / g_c)))
    peaks = peaks_gpu(score, topk, nms_px)
    cands = []
    for x, y, v in peaks:
        rot, hb = tmpl[int(tag[y, x])][2]
        ne = win.px_to_ne(np.array([float(x), float(y)]))[0]
        cands.append(dict(ne=(float(ne[0]), float(ne[1])), score=v, rot=float(rot), band_h=hb))
    del score, tag
    torch.cuda.empty_cache()
    info = dict(coarse_gsd=g_c, frame_px=qm.shape, window_px=rv.shape, footprint_m=fp_m, t_map=t_map, t_feat=t_feat,
                bands_h=[round(float(b), 1) for b in bands], t_total=time.perf_counter() - t0, pool=K, feat_src=src, **band_info)
    return cands, info


def _block_vote(results, block_check, min_score, lim, topn=3):
    """Second opinion (see area_localize block_check): count agreeing blocks for the top-N fine scores (their match
    states were kept), pick the clear block winner or None."""
    from .dense import block_matches, crop_consistency
    B, D = block_check
    top = sorted([x for x in results if "_state" in x], key=lambda x: -x["fine_score"])[:topn]
    if not top:
        return None
    for x in top:
        q, qmask, ref_img, ref_valid, origin, m, kw, gsd = x["_state"]
        fp, _ = block_matches(q, qmask, ref_img, ref_valid, origin, m, **kw)
        x["n_agree"] = int(len(fp))
        if not np.isfinite(x.get("crop_max_m", np.inf)):
            mx, _ = crop_consistency(q, qmask, ref_img, ref_valid, origin, m, **kw)
            x["crop_max_m"] = mx * gsd
    nb = sorted(top, key=lambda x: -x["n_agree"])
    best, second = nb[0], (nb[1]["n_agree"] if len(nb) > 1 else 0)
    if (best["n_agree"] >= B and best["n_agree"] - second >= D and best["fine_score"] >= min_score
            and best["crop_max_m"] <= lim):
        return best
    return None


def _recheck(b, recheck, frame_fn, ref_sampler, info, t0, time_budget_s, band_scale, max_off_nadir_deg,
             rotations, scales, try_search, lim, min_score, margin):
    """area_localize recheck: wide precise search centred on the decided winner b -> (winner, still decided)."""
    from .scoring import ps_sigma
    r_m, mode = float(recheck[0]), str(recheck[1])
    assert mode in RECHECK_MODES and r_m > 0, recheck
    tr = time.perf_counter()
    info["recheck_winner_score"] = float(b["fine_score"])
    if time_budget_s is not None and tr - t0 > time_budget_s:
        info.update(recheck_action="skipped", recheck_ms=0.0)
        return b, True
    wne = np.asarray(b["est"], float)
    Fr = frame_fn(tuple(wne))
    if band_scale and np.isfinite(b.get("band_h", np.nan)):
        Fr = replace(Fr, h=float(b["band_h"]))
    d = localize_dense(Fr, ref_sampler, tuple(wne), Fr.h / Fr.cam.fx, search_m=r_m, max_off_nadir_deg=max_off_nadir_deg,
                       crop_test=False, crop_later=True, rotations=rotations, scales=tuple(scales), feat=features,
                       try_search=try_search)
    ok = bool(d.get("success"))
    rc_ne = np.array([d.get("est_n", np.nan), d.get("est_e", np.nan)], float)
    rc_score = float(d.get("dense_score", np.nan)) if ok else np.nan
    dist = float(np.hypot(*(rc_ne - wne))) if ok else np.nan
    near = max(2.0 * float(ps_sigma(Fr.h, Fr.cam.fx)), lim)
    rc_crop = np.nan
    if ok and dist > near and rc_score > b["fine_score"]:      # crop test only when the spot could matter
        rc_crop = float(crop_from_state(d).get("crop_max_m", np.inf))
    d.pop("_crop_args", None)
    action, can = recheck_decision(float(b["fine_score"]), rc_score, dist, near, rc_crop, min_score, lim, margin, mode)
    info.update(recheck_score=rc_score, recheck_dist_m=dist, recheck_ne=(float(rc_ne[0]), float(rc_ne[1])),
                recheck_crop_m=rc_crop, recheck_near_m=near, recheck_action=action, recheck_would_move=can,
                recheck_ms=(time.perf_counter() - tr) * 1000)
    if action == "refused":
        return b, False
    if action == "moved":
        return dict(ne=(float(rc_ne[0]), float(rc_ne[1])), est=(float(rc_ne[0]), float(rc_ne[1])), fine_score=rc_score,
                    crop_max_m=rc_crop, band_h=b.get("band_h", np.nan), source="recheck"), True
    return b, True


RECHECK_MODES = ("refuse", "move", "log")


def recheck_decision(win_score, rc_score, dist_m, near_m, rc_crop_m, min_score, crop_lim_m, margin, mode):
    """Decision of the re-check around a decided winner (area_localize recheck). rc_* = best spot of the wide search
    centred on the winner, dist_m = its distance from the winner. Returns (action, can_move):
      'failed'    the wide search gave nothing -> keep the winner;
      'confirmed' its best is the winner itself (within near_m) or nothing farther scores higher -> keep;
      otherwise a clearly different spot scores HIGHER than the winner:
      'moved'     mode "move" and that spot passes min_score, the crop limit and beats the winner by >= margin;
      'refused'   mode "refuse", or "move" but the spot does not pass -> no match;
      'logged'    mode "log": record only, the decision is unchanged.
    can_move: whether a move would pass (logged so refuse vs move can be compared offline from one run)."""
    assert mode in RECHECK_MODES, mode
    if not (np.isfinite(rc_score) and np.isfinite(dist_m)):
        return "failed", False
    if dist_m <= near_m or not rc_score > win_score:
        return "confirmed", False
    can = bool(rc_score >= min_score and np.isfinite(rc_crop_m) and rc_crop_m <= crop_lim_m
               and rc_score - win_score >= margin)
    if mode == "log":
        return "logged", can
    if mode == "move" and can:
        return "moved", True
    return "refused", can


def area_localize(frame_fn, ref_sampler, start_ne, radius_m, max_px=2500, rotations=(-3, -1.5, 0, 1.5, 3),
                  topk=8, fine_search_m=None, extra_candidates_ne=(), min_score=0.12, crop_max_m=None,
                  max_off_nadir_deg=60.0, min_height_m=20.0, crop_sigma=0.5, margin=0.03, refine=True, height_fn=None,
                  early_stop=None, band_tol=0.0, max_bands=6, smooth_frac=0.5, scale_unc=None, band_px=4.0,
                  time_budget_s=None, pool=1, pool_sigma=3.0, feat_sampler=None, coarse_rotations=None, crop_px=0.0,
                  lazy_crop=True, scales=(1.0,), band_scale=False, block_check=None, block_topn=3, strong=None,
                  try_search="grid", recheck=None, coarse_off_nadir=None, **cfog_kw):
    """frame_fn(ne) -> Frame flattened with the ground height at map-frame position ne (DEM); frame_fn(None) ->
    Frame with the raw altitude reading (no ground correction).
    start_ne: search start in the map frame. extra_candidates_ne: optional [(n, e), ...] from another
    candidate generator (plug-in). height_fn: optional vectorised flying height above ground at map-frame
    positions (DEM) -> the coarse search follows the terrain (see coarse_search).
    early_stop: optional (tau, m_stop[, k_min]): check candidates in order (extra candidates first, then coarse score) and
    stop as soon as the best passing one scores >= tau and beats every other checked candidate by >= m_stop (use
    m_stop >= margin), but never before k_min checks (default 1). k_min 1 answered 2 look-alikes on Changsha (the true
    spot never checked); k_min 4: same dev score as checking all 16 with 6.6 checks, 0 wrong on Changsha
    (scripts/a11_early_stop_replay.py, RESEARCH.md s.42).
    time_budget_s: stop checking further candidates once this many seconds have passed since the start (the Jetson's
    30 s limit); the safety rule is then applied to the candidates checked so far.
    scales: photo-scale tries in the precise checks; band_scale: flatten each candidate with the height of the coarse
    band that won there (per-photo scale, calibration-free; use a wide scale_unc + more max_bands then).
    block_check=(B, D): second opinion when the score rule refuses (close look-alikes): among the block_topn best fine
    scores, the candidate whose 6x6 blocks most often agree with its own answer (each block matched on its own) wins if
    >= B blocks agree and >= D more than for the next candidate (and it passes the score bar and crop limit). Dev set,
    all 500 frames, 5 km start (scripts/a8_block_rule.py): true candidates median 25 agreeing blocks, look-alikes 2
    (99th percentile 12); (12, 8): 0.861 vs 0.759, 0 wrong in both area halves.
    strong=(tau, m_strong): a best candidate with fine score >= tau needs only margin >= m_strong (weaker ones still
    need `margin`). Meant WITHOUT early stop (every candidate checked, so a better-scoring true spot further down the
    coarse list still wins): dev all 500, offline replay (0.15, 0): 0.818, 0 wrong vs early stop 0.802; the early
    stop answered 2 look-alikes on the independent Changsha region (true spot never checked; RESEARCH.md s.37b).
    try_search: "grid" / "c2f" for the turn x scale tries of the precise checks (ppt.dense.match_dense).
    recheck=(radius_m, mode): once a winner is decided (any rule), one more precise search of +-radius_m centred on it
    (same settings; the normal fine window is only fine_search_m, ~60 m). If its best spot lies farther than
    max(2 PS sigma, crop limit) from the winner AND scores higher, the coarse step probably missed the true spot next
    to a look-alike (Changsha 0072: answered look-alike 0.359, truth 77 m away 0.434): mode "refuse" -> no match,
    "move" -> answer that spot if it passes min_score, the crop limit and beats the winner by >= margin (else refuse),
    "log" -> record only. Skipped when the time budget is used up. Logged in info: recheck_score, recheck_dist_m,
    recheck_ne, recheck_crop_m, recheck_action, recheck_would_move, recheck_ms (see recheck_decision).
    coarse_off_nadir=(deg, from_h) (experimental, 2026-11-10): the coarse pass flattens the photo only up to `deg` off
    nadir when the flying height is >= from_h m (precise checks keep max_off_nadir_deg). Why: the stretched outer ring of
    a flattened wide-angle photo moves most with tilt / height errors (a tilt error d shifts ground seen at off-nadir
    angle t by ~h*d/cos(t)^2), which at 1-2 km smears it by several coarse cells.
    Returns dict(success, est_n, est_e, dense_score, crop_max_m, candidates, info)."""
    t0 = time.perf_counter()
    F0 = frame_fn(start_ne)
    if not np.isfinite(F0.h) or F0.h < min_height_m:  # start point on high ground: raw altitude for the coarse pass
        F0 = frame_fn(None)
    # coarse_rotations: turn tries for the coarse pass only (fewer = faster; each turn = one FFT pass per band);
    # the precise checks always use `rotations`
    crot = tuple(coarse_rotations) if coarse_rotations is not None else rotations
    c_mo = max_off_nadir_deg
    if coarse_off_nadir is not None and np.isfinite(F0.h) and F0.h >= float(coarse_off_nadir[1]):
        c_mo = min(max_off_nadir_deg, float(coarse_off_nadir[0]))
    cands, info = coarse_search(F0, ref_sampler, start_ne, radius_m, max_px, crot, topk,
                                max_off_nadir_deg=c_mo, height_fn=height_fn, min_height_m=min_height_m,
                                band_tol=band_tol, max_bands=max_bands, smooth_frac=smooth_frac, scale_unc=scale_unc,
                                band_px=band_px, pool=pool, pool_sigma=pool_sigma, feat_sampler=feat_sampler,
                                **cfog_kw)
    extra = [dict(ne=(float(ne[0]), float(ne[1])), score=np.nan, rot=0.0, source="extra") for ne in extra_candidates_ne]
    cands = extra + cands                  # extra candidates first (order does not matter without early_stop)
    fine_m = fine_search_m if fine_search_m else max(60.0, 3 * info.get("coarse_gsd", 5.0) + 30.0)
    from .scoring import ps_sigma
    # crop limit: crop_sigma x PS sigma, but at least crop_px photo pixels (the crop parts of a high-altitude photo
    # disagree by a few of its ~5-15 m pixels even when right; SIMULATED 500-2000 m, h2_area_rule: 4 px floor ->
    # honest 0.86 vs 0.60, 0 wrong; no change on the real 100-360 m frames)
    lim = crop_max_m if crop_max_m is not None else max(crop_sigma * float(ps_sigma(F0.h, F0.cam.fx)),
                                                        crop_px * F0.h / F0.cam.fx)

    def _passes(c):
        return c["fine_ok"] and c["fine_score"] >= min_score and c["crop_max_m"] <= lim

    results = []
    for c in cands:
        if time_budget_s is not None and results and time.perf_counter() - t0 > time_budget_s:
            info["budget_stop_at"] = len(results)
            break
        Fc = frame_fn(c["ne"])
        if band_scale and np.isfinite(c.get("band_h", np.nan)) and np.isfinite(Fc.h) and Fc.h >= min_height_m:
            # per-photo scale: flatten with the flying height of the coarse band that won here (the photo's own scale
            # estimate) instead of DEM height x calibration, which may come from another flight / site
            Fc = replace(Fc, h=float(c["band_h"]))
        if not np.isfinite(Fc.h) or Fc.h < min_height_m:
            # the ground at this candidate would be (almost) above the drone: physically impossible -> drop it
            c.update(fine_ok=False, fine_score=np.nan, crop_max_m=np.inf, est=(np.nan, np.nan), dropped="below_ground")
            results.append(c)
            continue
        # tilt refinement only for the final winner (below). Crop test: lazy_crop -> only for the candidate with the
        # top fine score so far (if it passes the score bar). That is exact: if the top scorer fails the crop test it
        # still counts as a rival in the margin rule (margin >= 0), so no other candidate can be answered; the crop
        # spread of any other candidate never changes the decision. Saves ~0.2 s per checked candidate.
        d = localize_dense(Fc, ref_sampler, c["ne"], Fc.h / Fc.cam.fx, search_m=fine_m,
                           max_off_nadir_deg=max_off_nadir_deg, crop_test=False if lazy_crop else min_score,
                           crop_later=lazy_crop, rotations=rotations, scales=tuple(scales), feat=features,
                           try_search=try_search)
        c.update(fine_ok=bool(d.get("success")), fine_score=d.get("dense_score", np.nan),
                 crop_max_m=d.get("crop_max_m", np.inf), est=(d.get("est_n", np.nan), d.get("est_e", np.nan)),
                 fine_rot=d.get("dense_rot", np.nan), fine_scale=d.get("dense_scale", np.nan))
        if d.get("dense_tries"):  # best turn/scale try in this window pointing > 1 PS sigma away (look-alike; logged)
            sg = float(ps_sigma(Fc.h, Fc.cam.fx))
            far = [t[2] for t in d["dense_tries"] if np.hypot(t[3], t[4]) > sg]
            c["alt_score"] = max(far) if far else np.nan
        results.append(c)
        sc = [x for x in results if x["fine_ok"] and np.isfinite(x["fine_score"])]
        if lazy_crop:   # the top score only grows, so only the candidate just checked can be the (new) top
            if sc and max(sc, key=lambda x: x["fine_score"]) is c and c["fine_score"] >= min_score:
                st = d.get("_crop_args")
                c["crop_max_m"] = crop_from_state(d).get("crop_max_m", np.inf)
                if st is not None:
                    d["_crop_args"] = st          # keep the match state for the block check
        if block_check is not None and "_crop_args" in d:   # keep match states of the current top-N only
            c["_state"] = d["_crop_args"]
            top = sorted(sc, key=lambda x: -x["fine_score"])[:block_topn]
            for x in results:
                if all(x is not t for t in top):
                    x.pop("_state", None)
        d.pop("_crop_args", None)
        if early_stop is not None:
            ok = [x for x in results if _passes(x)]
            if ok:
                b = max(ok, key=lambda x: x["fine_score"])
                oth = [x["fine_score"] for x in results if x is not b and np.isfinite(x.get("fine_score", np.nan))]
                k_min = int(early_stop[2]) if len(early_stop) > 2 else 1     # never stop before k_min checks
                if (len(results) >= k_min and b["fine_score"] >= early_stop[0]
                        and (not oth or b["fine_score"] - max(oth) >= early_stop[1])):
                    info["early_stop_at"] = len(results)
                    break
    # Area-mode safety rule (searching ~78 km^2 gives many look-alikes; chosen honestly on the dev set, a3_area_rule):
    # decent score AND the 4 crop parts agree within crop_sigma x PS sigma AND the best beats the runner-up by `margin`.
    passing = [c for c in results if _passes(c)]
    out = dict(success=False, candidates=results, info=info, fine_search_m=fine_m, crop_limit_m=lim)
    b, decided = None, False
    if passing:
        b = max(passing, key=lambda c: c["fine_score"])
        others = [c["fine_score"] for c in results if c is not b and np.isfinite(c.get("fine_score", np.nan))]
        out["margin"] = b["fine_score"] - max(others) if others else np.inf
        decided = out["margin"] >= margin
        if decided:
            out["decided_by"] = "score"
        if not decided and strong is not None and b["fine_score"] >= strong[0] and out["margin"] >= strong[1]:
            decided = True
            out["decided_by"] = "strong"
    over_budget = time_budget_s is not None and time.perf_counter() - t0 > time_budget_s
    if not decided and block_check is not None and not over_budget:
        bb = _block_vote(results, block_check, min_score, lim, block_topn)
        out["block_counts"] = [int(x["n_agree"]) for x in results if "n_agree" in x]
        if bb is not None:
            b, decided = bb, True
            out["decided_by"] = "blocks"
    for x in results:
        x.pop("_state", None)
    if decided and recheck is not None:
        b, decided = _recheck(b, recheck, frame_fn, ref_sampler, info, t0, time_budget_s, band_scale,
                              max_off_nadir_deg, rotations, scales, try_search, lim, min_score, margin)
    if decided:
        est = b["est"]
        if refine:  # tilt + position refinement for the winner only
            Fb = frame_fn(b["ne"])
            if band_scale and np.isfinite(b.get("band_h", np.nan)):
                Fb = replace(Fb, h=float(b["band_h"]))
            # same window + frame as the winner's precise check -> its best turn/scale try wins again: try only that
            # one (identical answer; the full turn walk here cost ~10 extra tries). Re-check winners: full walk.
            wr, ws = b.get("fine_rot", np.nan), b.get("fine_scale", np.nan)
            same = np.isfinite(wr) and np.isfinite(ws)
            d = localize_dense(Fb, ref_sampler, b["ne"], Fb.h / Fb.cam.fx, search_m=fine_m,
                               max_off_nadir_deg=max_off_nadir_deg, rotations=(float(wr),) if same else rotations,
                               scales=(float(ws),) if same else tuple(scales),
                               feat=features, refine=True, try_search=try_search)
            if d.get("success") and np.hypot(d["est_n"] - est[0], d["est_e"] - est[1]) <= fine_m:
                est = (d["est_n"], d["est_e"])
                out["refined"] = bool(d.get("refined", False))
        out.update(success=True, est_n=est[0], est_e=est[1], dense_score=b["fine_score"],
                   crop_max_m=b["crop_max_m"], stage="area")
    out["info"]["t_all"] = time.perf_counter() - t0
    return out
