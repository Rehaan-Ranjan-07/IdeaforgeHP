"""Whole-area search (start point up to ~5 km off): coarse CFOG correlation over the search square, precise check of the top-k peaks, re-check and tilt refinement of the winner."""
from __future__ import annotations

import time
from dataclasses import replace

import cv2
import numpy as np

from high_alt.runner.matching.dense import RefFFT, _turn, cfog, match_translation
from high_alt.runner.pipeline import Frame, crop_from_state, finish_from_state, localize_dense, reference_window
from high_alt.common import fast as _fast
from high_alt.image_proc.photo.rectify import footprint_window, rectify


def _gauss1d(sigma):
    r = max(1, int(round(4 * sigma)))           # OpenCV uses ~8 sigma + 1 taps for float images
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def cfog_torch(img, mask=None, n_orient: int = 9, sigma_grad: float = 1.0, sigma_space: float = 2.5,
               as_tensor: bool = False, lohi=None, fill=None):
    """Same features as ppt.matching.dense.cfog, computed with torch (GPU if available). Returns numpy (H, W, C), or a
    torch tensor (H, W, C) left on the device when as_tensor=True (saves a big copy for whole-area searches).
    lohi / fill (7.2.0, used by map_prep.coarse_feat): a fixed contrast stretch (lo, hi) and a fixed value for the masked
    pixels, instead of this image's own 1 / 99 % limits and median, so features built tile by tile over the whole map do
    not change from tile to tile. None (the default) = the original behaviour, unchanged."""
    import torch
    import torch.nn.functional as F
    from high_alt.common.device import device
    dev = device()
    a = img.astype(np.float32)
    if a.ndim == 3:
        a = a.mean(-1)
    gq = bool(_fast.ON.get("gpu_quantile")) and dev == "cuda" and a.size > 0 and lohi is None
    if lohi is not None:
        lo, hi = float(lohi[0]), float(lohi[1])
    elif gq:      # FAST gpu_quantile: the 1 / 99 % limits on the GPU (same subsampling as below, linear interpolation like numpy)
        ta = torch.from_numpy(a).to(dev)
        tm = torch.from_numpy(np.ascontiguousarray(mask, bool)).to(dev) if mask is not None and mask.any() else None
        tv = ta[tm] if tm is not None else ta.reshape(-1)
        if tv.numel() > 2_000_000:
            tv = tv[:: tv.numel() // 2_000_000]
        lo, hi = (torch.quantile(tv, torch.tensor([0.01, 0.99], device=dev, dtype=tv.dtype)).tolist() if tv.numel()
                  else (0.0, 1.0))
    else:
        v = a[mask] if mask is not None and mask.any() else a.ravel()
        if v.size > 2_000_000:
            v = v[:: v.size // 2_000_000]
        lo, hi = np.percentile(v, [1, 99]) if v.size else (0.0, 1.0)
    # contrast stretch + masked fill on the GPU with numpy's exact arithmetic (identical output, ~0.4 s less for a
    # 5000 px map window): numpy 2 does (a - lo) / d in float64, clips, casts to float32; np.median of float32 =
    # middle value, or the float32 mean of the middle pair
    t = ta if gq else torch.from_numpy(a).to(dev)
    t = ((t.double() - float(lo)) / float(max(hi - lo, 1e-6))).clamp_(0.0, 1.0).float()
    if mask is not None:
        mt = torch.from_numpy(np.ascontiguousarray(mask, bool)).to(dev)
        med = 0.0
        if fill is not None:
            med = float(fill)
        elif mask.any():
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

    from high_alt.runner.matching import dense as _dense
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
        from high_alt.common.device import device
        if device() == "cuda":
            return cfog_torch(img, mask, n_orient, sigma_grad, sigma_space)
    except Exception:
        pass
    return cfog(img, mask, n_orient, sigma_grad, sigma_space)


def flatten(frame: Frame, gsd: float, max_off_nadir_deg: float = 60.0):
    """PPT-flatten a frame at `gsd` m/px -> (img, mask, drone pixel)."""
    from high_alt.runner.pipeline import flat_frame
    q, qm, win = flat_frame(frame, gsd, max_off_nadir_deg)     # FAST tmpl_cache: one flattening per photo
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
    from high_alt.image_proc.photo.rectify import Window
    from high_alt.runner.matching.dense import edge_support_px
    pad = max(pad, edge_support_px(1.0, sigma_space))   # a larger edge kernel needs a wider tile overlap
    H, W = win.height, win.width
    from high_alt.common.device import device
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
    from high_alt.common.device import device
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
    from high_alt.common.device import device
    dev = device()
    H, W = rmask.shape
    rm = torch.from_numpy(np.ascontiguousarray(rmask, np.float32)).to(dev)
    Rt = torch.from_numpy(np.ascontiguousarray(R, np.float32)).to(dev) if isinstance(R, np.ndarray) else R
    n = rm.sum().clamp(min=1)
    from high_alt.runner.matching.dense import fast_len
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


def score_map_gpu(spec, templates, min_overlap=0.85, band_bits=None):
    """Score every template against the map spectra -> (score, tag_idx) in DRONE-PIXEL coordinates of the map
    window: score[y, x] = best score with the drone at window pixel (x, y).
    templates: list of (Qz (h, w, C), qm (h, w), tag, (ux, uy) int drone pixel in the template, band).
    band_bits (H, W int32): bit b set where band b (a photo scale) may score - the frame scale has to fit the ground
    height there (a place can accept several neighbouring scales); None = every template scores everywhere.
    The channel sum is accumulated in place against conj(map spectra) computed once per photo, each band's mask is
    built once, and only the template's own placement area of the best-score map is updated."""
    import torch
    from high_alt.common.device import device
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
    from high_alt.common.device import device
    from high_alt.runner.matching import dense as _dense
    dev = device()
    if torch.is_tensor(imgs):                      # already on the device (coarse_gpu_templates): no upload
        a, mk = imgs.to(dev, torch.float32), masks.to(dev, torch.bool)
    else:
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
    from high_alt.common.device import device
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
    from high_alt.common.device import device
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
    for j, (Qz, qmf, tag, uxy, band, n_q, e_q) in enumerate(templates):
        h, w = qmf.shape
        if n_q < 50 or h > H or w > W:
            continue
        acc = None
        for c in range(Qz.shape[-1]):
            FQ = _rfft2_small(Qz[..., c].contiguous(), HP, WP)
            if acc is None:
                acc = FQ.mul_(FRc[c])
            else:
                acc.addcmul_(FRc[c], FQ)
            del FQ
        acc = torch.conj_physical_(acc)
        Fm = _rfft2_small(qmf, HP, WP).conj()
        inv = torch.fft.irfft2(torch.stack([acc, spec["FE"] * Fm, spec["FM"] * Fm]), s=(HP, WP))[:, : H - h + 1, : W - w + 1]
        del acc, Fm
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


def _rfft2_small_b(x, H, W):
    """_rfft2_small for a batch (b, h, w) -> (b, H, W//2+1): the same row-then-column FFTs, one call for the batch."""
    import torch
    return torch.fft.fft(torch.fft.rfft(x, n=W, dim=-1), n=H, dim=-2)


def _coarse_chunk(spec_bytes_unit, batch_mb):
    """Templates per FFT chunk of score_map_gpu_b: about 6 map-sized complex tensors live per template of a chunk (template
    FFT / accumulator, mask FFT, the 3-way stack and its inverse), so the chunk fits batch_mb. 1 = the sequential memory
    profile. Large windows (5000 px) get chunks of 1; the smaller windows of higher frames get 4-9."""
    return int(max(1, min(16, (batch_mb * 2 ** 20) // (6 * spec_bytes_unit))))


def score_map_gpu_b(spec, templates, min_overlap=0.85, band_bits=None, batch_mb=None):
    """score_map_gpu_t with the templates of one height band processed in chunks (FAST coarse_batch_rot).

    Same maths and the same per-template accumulation order (channel 0..C-1), the same strict `>` merge in template order
    (the earlier template wins a tie), so the result equals score_map_gpu_t up to float rounding. What changes is the work
    per template:
      * the map spectrum FRc[c] is read once per chunk instead of once per template (broadcast multiply-accumulate);
      * the template FFTs of a chunk are one batched call per channel (fewer launches);
      * the inverse FFTs run as ifft over rows, crop to the valid rows, then c2r: the c2r pass skips the rows that
        score_map_gpu_t computed and sliced away;
      * the elementwise tail works in place on the cropped (valid + in-frame) region only.
    Templates of a band share a shape (the rotations of one shrunk frame); any template that does not is a chunk of its own.
    batch_mb (default env PPT_COARSE_BATCH_MB, 1024) bounds the extra GPU memory a chunk may use."""
    import os
    import torch
    from high_alt.common.device import device
    dev = device()
    H, W = spec["H"], spec["W"]
    HP, WP = spec.get("P", (H, W))
    Wc = WP // 2 + 1
    if batch_mb is None:
        batch_mb = float(os.environ.get("PPT_COARSE_BATCH_MB", "1024"))
    cap = _coarse_chunk(HP * Wc * 8, batch_mb)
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
    FRc, FE, FM = spec["FRc"], spec["FE"], spec["FM"]
    best = torch.full((H, W), -1.0, device=dev)
    best_tag = torch.full((H, W), -1, dtype=torch.int16, device=dev)
    valid = []
    for j, t in enumerate(templates):
        h, w = t[1].shape
        if t[5] < 50 or h > H or w > W:
            continue
        valid.append((j, t))
    chunks, cur = [], []
    for jt in valid:                                     # consecutive templates of one band and shape, at most cap each
        if cur and (len(cur) >= cap or jt[1][4] != cur[0][1][4] or jt[1][0].shape != cur[0][1][0].shape):
            chunks.append(cur)
            cur = []
        cur.append(jt)
    if cur:
        chunks.append(cur)
    for chunk in chunks:
        h, w = chunk[0][1][1].shape
        nr, nc = H - h + 1, W - w + 1
        acc = None
        for c in range(chunk[0][1][0].shape[-1]):
            FQ = _rfft2_small_b(torch.stack([t[0][..., c] for _, t in chunk]), HP, WP)
            if acc is None:
                acc = FQ.mul_(FRc[c])
            else:
                acc.addcmul_(FRc[c], FQ)
            del FQ
        acc = torch.conj_physical_(acc)
        Fm = _rfft2_small_b(torch.stack([t[1] for _, t in chunk]), HP, WP).conj()
        X = torch.stack([acc, FE * Fm, FM * Fm])         # (3, b, HP, Wc)
        del acc, Fm
        Y = torch.fft.ifft(X, n=HP, dim=-2)[..., :nr, :]
        del X
        inv = torch.fft.irfft(Y, n=WP, dim=-1)[..., :nc]
        del Y
        for i, (j, (Qz, qmf, tag, uxy, band, n_q, e_q)) in enumerate(chunk):
            ux, uy = int(uxy[0]), int(uxy[1])
            x0, y0 = max(0, -ux), max(0, -uy)
            x1, y1 = min(nc, W - ux), min(nr, H - uy)
            if x1 <= x0 or y1 <= y0:
                continue
            S, e_r, ov = inv[0, i, y0:y1, x0:x1], inv[1, i, y0:y1, x0:x1], inv[2, i, y0:y1, x0:x1]
            e_r.mul_(e_q).clamp_(min=1e-9).sqrt_()
            S.div_(e_r)
            ov.div_(n_q)
            S.masked_fill_(ov < min_overlap, -1.0)
            ys, xs = slice(y0 + uy, y1 + uy), slice(x0 + ux, x1 + ux)
            if bb is not None:
                S.masked_fill_(_off(band)[ys, xs], -1.0)
            reg = best[ys, xs]
            upd = S > reg
            reg.copy_(torch.where(upd, S, reg))
            best_tag[ys, xs].masked_fill_(upd, j)
            del upd
        del inv
    return best, best_tag


def _warp_batch_gpu(a, m, uav, rotations):
    """The turned copies of one shrunk frame, all on the device: a (h, w) float32 tensor, m (h, w) bool tensor, drone pixel
    uav (x, y). Returns (B, h, w) float32 pictures and (B, h, w) bool masks, one per rotation (deg), scale 1. Same
    geometry as dense._turn_gpu (destination pixel reads the source at A^-1, pixel centres, bilinear picture, nearest
    mask, zero outside) for every rotation in one grid_sample; 0 deg is the frame itself, like _turn."""
    import torch
    import torch.nn.functional as F
    h, w = a.shape
    dev = a.device
    Ai = np.stack([cv2.invertAffineTransform(cv2.getRotationMatrix2D((float(uav[0]), float(uav[1])), float(r), 1.0))
                   for r in rotations]).astype(np.float64)                             # (B, 2, 3)
    At = torch.as_tensor(Ai, device=dev)
    ys, xs = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float64),
                            torch.arange(w, device=dev, dtype=torch.float64), indexing="ij")
    sx = At[:, 0, 0, None, None] * xs + At[:, 0, 1, None, None] * ys + At[:, 0, 2, None, None]
    sy = At[:, 1, 0, None, None] * xs + At[:, 1, 1, None, None] * ys + At[:, 1, 2, None, None]
    grid = torch.stack([2.0 * sx / max(w - 1, 1) - 1.0, 2.0 * sy / max(h - 1, 1) - 1.0], -1).float()   # (B, h, w, 2)
    B = len(rotations)
    img = F.grid_sample(a[None, None].expand(B, 1, h, w), grid, mode="bilinear", padding_mode="zeros",
                        align_corners=True)[:, 0]
    msk = F.grid_sample(m.float()[None, None].expand(B, 1, h, w), grid, mode="nearest", padding_mode="zeros",
                        align_corners=True)[:, 0] > 0.5
    for i, r in enumerate(rotations):
        if float(r) == 0.0:                                                          # _turn returns the frame unchanged
            img[i], msk[i] = a, m
    return img, msk


def templates_gpu_resident(q, qm, uav, bands, fx, g_c, rotations):
    """templates_gpu for the plain fingerprint (K = 1) with the geometry on the device too (FAST coarse_gpu_templates):
    per band the shrunk frame is uploaded once, all rotations are warped by one batched grid_sample and featurised by
    cfog_batch_t without leaving the GPU. Returns the same tuples as templates_gpu."""
    import torch
    from high_alt.common.device import device
    dev = device()
    out = []
    for b, hb in enumerate(bands):
        qc, mc, uc = shrink(q, qm, uav, (hb / fx) / g_c)
        a = torch.from_numpy(np.ascontiguousarray(qc, np.float32)).to(dev)
        m = torch.from_numpy(np.ascontiguousarray(mc, bool)).to(dev)
        imgs, masks = _warp_batch_gpu(a, m, uc, rotations)
        Q = cfog_batch_t(imgs, masks)
        Mf = masks.float()
        n_q_t = Mf.sum((1, 2))
        mean = (Q * Mf[..., None]).sum((1, 2)) / n_q_t.clamp(min=1)[:, None]
        Qz = (Q - mean[:, None, None, :]) * Mf[..., None]
        e_q_t = (Qz.double() ** 2).sum((1, 2, 3))
        n_q, e_q = n_q_t.cpu().numpy(), e_q_t.cpu().numpy()                                  # one sync per band
        u = np.asarray(uc, float)
        for i, rot in enumerate(rotations):
            out.append((Qz[i], Mf[i], (rot, float(hb)), (int(round(u[0])), int(round(u[1]))), b, float(n_q[i]), float(e_q[i])))
    return out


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


def scale_bands(h, tol, unc, max_bands=6, h_ref=None, up=0.0, info=None):
    """Band heights on a log grid (spacing 2*tol, anchored at h_ref) that the places in the search disc need: a
    place with height h may be at any height in h*(1 +- unc), so it needs every grid band within unc + tol of h.
    Keeps the max_bands bands needed by most places.
    up > 0 (opt-in, --coarse-temp-max): ASYMMETRIC allowance, a place may also use bands up to `up` (log units, = log f(T) of the
    barometric height factor) ABOVE the usual range: band centres c with  log h - unc - tol <= c <= log h + up + unc + tol.
    info (optional dict) gets bands_wanted = how many grid bands at least 1% of the places need (before the max_bands cut)."""
    lh = np.log(np.asarray(h, float))
    lh = lh[np.isfinite(lh)]
    if lh.size == 0:
        return np.array([h_ref]) if h_ref else np.array([])
    c0 = np.log(h_ref) if h_ref else float(np.median(lh))
    k0 = int(np.floor((lh.min() - unc - tol - c0) / (2 * tol)))
    k1 = int(np.ceil((lh.max() + up + unc + tol - c0) / (2 * tol)))
    centres = c0 + 2 * tol * np.arange(k0, k1 + 1)
    if up:
        need = np.array([((c - lh >= -(unc + tol) - 1e-9) & (c - lh <= up + unc + tol + 1e-9)).sum() for c in centres])
    else:
        need = np.array([(np.abs(lh - c) <= unc + tol + 1e-9).sum() for c in centres])
    keep = [i for i in np.argsort(-need, kind="stable")[:max_bands] if need[i] >= max(1, 0.01 * lh.size)]
    if info is not None:
        info["bands_wanted"] = int((need >= max(1, 0.01 * lh.size)).sum())
    return np.exp(centres[keep])


def band_fit(lh, hb, unc, tol, up=0.0, shift=0.0):
    """Which places (log heights lh) may use the band of height hb. Default (up = shift = 0): |log h - log hb| <= unc + tol (the
    original test). Opt-in: the place's expected height is h x exp(shift) and the band may lie up to `up` (log units) above it."""
    if up or shift:
        d = np.log(hb) - (lh + shift)            # band above (+) / below (-) the place's expected height
        return (d >= -(unc + tol) - 1e-9) & (d <= up + unc + tol + 1e-9)
    return np.abs(lh - np.log(hb)) <= unc + tol + 1e-9


def height_grid(height_fn, win, step_px):
    """Flying height above ground on a sparse grid of the window (every step_px pixels) -> (h grid, xs, ys)."""
    xs = np.arange(0, win.width, step_px, dtype=float)
    ys = np.arange(0, win.height, step_px, dtype=float)
    X, Y = np.meshgrid(xs, ys)
    ne = win.px_to_ne(np.column_stack([X.ravel(), Y.ravel()]))
    return np.asarray(height_fn(ne), float).reshape(X.shape), xs, ys


# Coarse turn tries: -12..12 deg in 3 deg steps (9 FFT passes per photo scale).
AREA_COARSE_ROTATIONS = (-12.0, -9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0)
ROTATIONS_WIDE = tuple(v / 10 for v in range(-120, 121, 15))   # unused by the pipeline
# Precise-check turns: -10..10 deg in 2 deg steps in a fixed +-60 m window (2 sigma at the highest frames, above the
# coarse-peak-to-truth distance; right answers only used turns within -6..+4.5 deg). See design_decisions/fine_stage_settings.md.
FINE_ROTATIONS = tuple(float(v) for v in range(-10, 11, 2))
FINE_WINDOW_M = 60.0
# The fixed windows were tuned for the Pokhran camera (fx 202.4 px, up to ~1600 m). They grow with the photo pixel
# h / fx (h = height above ground at the checked place) once coarser than at 1600 m on that camera:
#   window = base x max(1, (h / fx) / GSD_REF),   GSD_REF = H_SCALE_FROM / FX_REF = 7.905 m
# Base 60 m: precise check, refinement, height sweep, tile re-anchor. Base 250 m: re-check, tile votes.
H_SCALE_FROM = 1600.0     # height (m) at which the reference camera starts scaling
FX_REF = 202.4            # reference focal length (px): the Pokhran camera the 60 / 250 m windows were tested on


def h_scaled(base_m, h, h_from=H_SCALE_FROM, fx=FX_REF):
    """base_m x max(1, (h / fx) / (h_from / FX_REF)) - grows with the photo pixel h / fx beyond GSD_REF = h_from / FX_REF.
    h_from None / 0 = base_m (the old fixed window); fx None = FX_REF."""
    if not h_from or h is None or not np.isfinite(h):
        return float(base_m)
    fx = FX_REF if fx is None or not np.isfinite(fx) or fx <= 0 else float(fx)
    return float(base_m) * max(1.0, (float(h) / fx) / (float(h_from) / FX_REF))


def coarse_search(frame, ref_sampler, start_ne, radius_m, max_px=5000, rotations=AREA_COARSE_ROTATIONS, topk=4,
                  max_off_nadir_deg=60.0, height_fn=None, max_bands=4, min_height_m=20.0, smooth_frac=0.5,
                  band_px=4.0, pool=1, pool_sigma=3.0, temp_up=0.0, temp_shift=0.0, coarse_feat=None):
    """Slide the (shrunk) flattened frame over the whole search square. Returns (candidates, info):
    candidates = list of dict(ne=(n, e), score, rot[, band_h]) in coarse-score order (map frame metres), at most topk.
    height_fn(ne (N, 2) map-frame metres) -> flying height above the ground there (N,), from the DEM. If given (and
    CUDA), the frame scale follows the ground height everywhere in the square (up to max_bands photo scales, each
    scoring only where it fits; places where the drone would be below ground are skipped). Without a DEM: one scale
    (the metadata altitude) on the GPU, or the CPU fallback.
    pool=K > 1 (with a DEM): pooled fingerprint (see pooled_map_features); K is capped so the fine pixel is never finer
    than the photo's own pixel (active for low frames only).
    coarse_feat (high_alt 7.2.0, opt-in): map_prep.coarse_feat.Bound of this frame. When given and a ladder level fits,
    the coarse pixel is rounded up to that level and the map features are cropped from the precomputed level instead of
    being read + computed (info["coarse_src"] = "precomputed"); otherwise the original path ("on_the_fly")."""
    try:
        from high_alt.common.device import device
        on_gpu = device() == "cuda"
    except Exception:
        on_gpu = False
    if height_fn is not None and on_gpu:
        return _coarse_search_bands(frame, ref_sampler, start_ne, radius_m, max_px, rotations, topk, max_off_nadir_deg,
                                    height_fn, max_bands, min_height_m, smooth_frac, band_px, pool, pool_sigma,
                                    temp_up, temp_shift, coarse_feat=coarse_feat)
    gsd0 = frame.h / frame.cam.fx
    q, qm, uav = flatten(frame, gsd0, max_off_nadir_deg)
    fp_m = max(qm.shape) * gsd0                                   # rough footprint size
    g_c = max(gsd0, (2 * radius_m + fp_m) / max_px)
    g_pre = coarse_feat.snap(g_c) if coarse_feat is not None else None
    if g_pre is not None:
        g_c = g_pre
    qc, mc, uc = shrink(q, qm, uav, gsd0 / g_c)
    t0 = time.perf_counter()
    win = reference_window(frame, start_ne, g_c, radius_m, max_off_nadir_deg)
    if g_pre is not None:
        R, rv = coarse_feat.window(win, as_tensor=on_gpu)
        t_map = time.perf_counter() - t0
    else:
        ref, rv = ref_sampler(win)
        t_map = time.perf_counter() - t0
        R = cfog_torch(ref, rv, as_tensor=True) if on_gpu else features(ref, rv)
        del ref
    t_feat = time.perf_counter() - t0 - t_map
    info = dict(coarse_gsd=g_c, frame_px=mc.shape, window_px=rv.shape, footprint_m=fp_m, t_map=t_map, t_feat=t_feat,
                coarse_src="precomputed" if g_pre is not None else "on_the_fly")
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


def _coarse_search_bands(frame, ref_sampler, start_ne, radius_m, max_px, rotations, topk, max_off_nadir_deg,
                         height_fn, max_bands, min_height_m, smooth_frac, band_px, pool, pool_sigma,
                         temp_up=0.0, temp_shift=0.0, coarse_feat=None):
    """GPU coarse search with the frame scale following the ground height (see coarse_search).
    smooth_frac > 0: the height used for the frame SCALE is averaged over a box of smooth_frac x footprint size
    (the photo's scale follows the mean surface it sees); the below-ground check always uses the raw heights.
    Opt-in barometric allowance (both default 0 = the old behaviour, bit-identical): temp_up = log f(T) widens the
    allowed band range upward (--coarse-temp-max); temp_shift = log f(T) re-centres the bands around h x f(T)
    (--coarse-centre-temp).
    coarse_feat (7.2.0, opt-in): see coarse_search. Used only when the plain (K = 1) fingerprint is chosen; frames that
    use the pooled fingerprint (K > 1) keep exactly the original path."""
    import torch
    fx = frame.cam.fx
    gsd0 = frame.h / fx
    q, qm, uav = flatten(frame, gsd0, max_off_nadir_deg)      # one flattening; each band only rescales it
    fp_m = max(qm.shape) * gsd0
    t0 = time.perf_counter()

    def plan(g_c):
        """Window, height bands and pooling factor of the coarse pass at pixel size g_c (the original code, unchanged)."""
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
        # SCALE-AWARE bands: every place may use any band within its plausible height range h*(1 +- unc) (altitude
        # reading error), bands spaced so the photo edge moves <= ~band_px/2 coarse px between them
        tpl_px = fp_m / g_c
        tol = float(np.clip(band_px / tpl_px, 0.01, 0.05))
        hv = hg[ok & inside]
        h_ref = float(np.median(hv)) if hv.size else frame.h
        unc = float(np.clip(2.5 / h_ref + 0.012, 0.02, 0.06))    # ~+-3.5% at 100 m, +-2% above ~300 m
        bi = {}
        if temp_shift:       # symmetric shift: bands around h x f(T), the usual +-(unc + tol)
            bands = scale_bands(hv * np.exp(temp_shift), tol, unc, max_bands, h_ref * np.exp(temp_shift), 0.0, bi)
        else:
            bands = scale_bands(hv, tol, unc, max_bands, h_ref, temp_up, bi)
        lh = np.log(np.maximum(np.where(np.isfinite(hg), hg, 1e-3), 1e-3))
        bits = np.zeros(hg.shape, np.int32)
        for b, hb in enumerate(bands):
            bits |= (band_fit(lh, hb, unc, tol, temp_up, temp_shift) << b).astype(np.int32)
        bits[~ok] = 0
        band_bits = bits[iy][:, ix]
        # pooled fingerprint: fine pixel g_c/K must not be finer than the photo's pixel at the highest band
        K = max(1, min(int(pool), int(np.floor(g_c * fx / max(float(np.max(bands)), 1e-3) + 1e-6)))) if pool > 1 else 1
        return win, band_bits, bands, K, tol, unc, bi

    g_c = max(gsd0, (2 * radius_m + fp_m) / max_px)
    win, band_bits, bands, K, tol, unc, bi = plan(g_c)
    src = "on_the_fly"
    if coarse_feat is not None and K == 1:
        g_pre = coarse_feat.snap(g_c)
        if g_pre is not None:
            p = plan(g_pre)
            if p[3] == 1:                                        # still the plain fingerprint at the ladder pixel
                g_c, src = g_pre, "precomputed"
                win, band_bits, bands, K, tol, unc, bi = p
    fast_gpu = bool(_fast.ON.get("coarse_gpu"))

    def _build_templates():
        if _fast.ON.get("coarse_gpu_templates") and K == 1:
            return templates_gpu_resident(q, qm, uav, bands, fx, g_c, rotations)
        return templates_gpu(q, qm, uav, bands, fx, g_c, K, rotations, pool_sigma)

    # FAST coarse_cpu_overlap: the templates do not depend on the map, so they are built in a worker thread while the map
    # is read and featurised here (cv2 / numpy / torch release the GIL)
    pool_ex = job = None
    if fast_gpu and _fast.ON.get("coarse_cpu_overlap"):
        from concurrent.futures import ThreadPoolExecutor
        pool_ex = ThreadPoolExecutor(max_workers=1)
        job = pool_ex.submit(_build_templates)
    try:
        if src == "precomputed":
            R, rv = coarse_feat.window(win, as_tensor=True)
            t_map = time.perf_counter() - t0                      # plan + crop/warp of the precomputed level
        elif K > 1:
            R, rv = pooled_map_features(ref_sampler, win, K, pool_sigma)
            t_map = time.perf_counter() - t0        # read + features together (tile by tile)
        else:
            ref, rv = ref_sampler(win)
            t_map = time.perf_counter() - t0
            R = cfog_torch(ref, rv, as_tensor=True)
            del ref
        t_feat = time.perf_counter() - t0 - t_map
        _sync = (lambda: torch.cuda.synchronize()) if __import__("os").environ.get("PPT_PROFILE") else (lambda: None)
        _sync(); t_a = time.perf_counter()
        tmpl = job.result() if job is not None else []         # with the overlap this is only the wait for the worker
    finally:
        if pool_ex is not None:
            pool_ex.shutdown(wait=True)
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
    if fast_gpu and job is None:
        tmpl = _build_templates()
    _sync(); t_b = time.perf_counter()
    spec = ref_spectra_gpu(R, rv)
    del R                                                    # free the features before scoring (GPU memory)
    if not _fast.ON.get("coarse_keep_cache"):                # FAST coarse_keep_cache: no cudaFree + re-alloc here
        torch.cuda.empty_cache()
    _sync(); t_c = time.perf_counter()
    score_fn = (score_map_gpu_b if _fast.ON.get("coarse_batch_rot") else score_map_gpu_t) if fast_gpu else score_map_gpu
    score, tag = score_fn(spec, tmpl, band_bits=band_bits)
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
    info = dict(coarse_gsd=g_c, frame_px=qm.shape, window_px=rv.shape, footprint_m=fp_m, t_map=t_map, t_feat=t_feat,
                bands_h=[round(float(b), 1) for b in bands], t_total=time.perf_counter() - t0, pool=K,
                tol=round(tol, 4), unc=round(unc, 4), t_tmpl=t_b - t_a, t_spec=t_c - t_b, t_score=t_d - t_c,
                n_tmpl=len(tmpl), bands_wanted=bi.get("bands_wanted"), temp_up=round(float(temp_up), 4),
                temp_shift=round(float(temp_shift), 4), coarse_src=src, tmpl_overlap=job is not None)
    return cands, info


LEGACY_RECHECK_MARGIN = 0.03   # unused by the pipeline
RECHECK_MARGIN = 0.0      # re-check moves to any clearly different higher-scoring spot passing the score bar + crop test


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
             min_score, margin=RECHECK_MARGIN, h_scale_from=None):
    """+-recheck_m precise search centred on the winner b -> the winner to answer (b itself or a moved spot)."""
    from high_alt.common.scoring import ps_sigma
    tr = time.perf_counter()
    info["recheck_winner_score"] = float(b["fine_score"])
    wne = np.asarray(b["est"], float)
    Fr = frame_fn(tuple(wne))
    recheck_m = h_scaled(recheck_m, Fr.h, h_scale_from, Fr.cam.fx)   # tile_hscale: photo pixel at the winner
    info["recheck_m"] = float(recheck_m)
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


def area_coarse(frame_fn, ref_sampler, start_ne, radius_m, topk=4, max_px=5000, coarse_rotations=AREA_COARSE_ROTATIONS,
                max_off_nadir_deg=60.0, min_height_m=20.0, max_bands=4, smooth_frac=0.5, band_px=4.0, pool=1,
                pool_sigma=3.0, height_fn=None, temp_up=0.0, temp_shift=0.0, coarse_feat=None):
    """Step 1, coarse search. frame_fn(ne) -> Frame flattened with the ground height at map-frame position ne (DEM);
    frame_fn(None) -> Frame with the raw altitude. Returns (candidates, info): max(topk, 2) peaks (so the refusal rule
    always has s1 and s2), in coarse-score order; only the first topk get the precise check (area_fine)."""
    F0 = frame_fn(start_ne)
    if not np.isfinite(F0.h) or F0.h < min_height_m:  # start point on high ground: raw altitude for the coarse pass
        F0 = frame_fn(None)
    cands, info = coarse_search(F0, ref_sampler, start_ne, radius_m, max_px, tuple(coarse_rotations), max(int(topk), 2),
                                max_off_nadir_deg=max_off_nadir_deg, height_fn=height_fn, max_bands=max_bands,
                                min_height_m=min_height_m, smooth_frac=smooth_frac, band_px=band_px, pool=pool,
                                pool_sigma=pool_sigma, temp_up=temp_up, temp_shift=temp_shift, coarse_feat=coarse_feat)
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
              window_formula=False, winner="checked", h_scale_from=None, deadline=None):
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
    h_scale_from (tile_hscale; the pipeline passes H_SCALE_FROM = 1600): the precise window (fine_m), the refinement's
    window + acceptance and the re-check window are multiplied by max(1, (h / fx) / (h_scale_from / FX_REF)), h = the
    height above ground of the place checked, fx = the photo's focal length; None = the fixed windows. Same logic otherwise.
    Returns dict(success, est_n, est_e, dense_score, crop_max_m, decided_by, candidates (the checked ones), info)."""
    from high_alt.common.scoring import ps_sigma
    if winner not in ("checked", "rank1"):
        raise ValueError(f"winner must be 'checked' or 'rank1', got {winner!r}")
    t0 = time.perf_counter()
    F0 = info.get("_F0") or frame_fn(None)
    # window_formula=True: window max(60, 3 x coarse cell + 30) m instead of the fixed 60 m
    fine_m = fine_search_m if fine_search_m else (max(60.0, 3 * info.get("coarse_gsd", 5.0) + 30.0) if window_formula
                                                   else FINE_WINDOW_M)
    # crop limit: crop_sigma x PS sigma, but at least crop_px photo pixels (the crop parts of a high-altitude photo
    # disagree by a few of its ~5-15 m pixels even when right)
    # tile_hscale: crop_px=None -> exactly crop_sigma x PS sigma (no pixel floor, no max); the pipeline uses 3 sigma
    if crop_max_m is not None:
        lim = crop_max_m
    elif crop_px is None:
        lim = crop_sigma * float(ps_sigma(F0.h, F0.cam.fx))
    else:
        lim = max(crop_sigma * float(ps_sigma(F0.h, F0.cam.fx)), crop_px * F0.h / F0.cam.fx)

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
        c["fine_m"] = h_scaled(fine_m, Fc.h, h_scale_from, Fc.cam.fx)   # tile_hscale: precise window at this candidate
        d = localize_dense(Fc, ref_sampler, c["ne"], Fc.h / Fc.cam.fx, search_m=c["fine_m"],
                           max_off_nadir_deg=max_off_nadir_deg, crop_test=False, crop_later=True, rotations=rotations,
                           scales=tuple(scales), feat=features, try_search=try_search,
                           keep_state=bool(_fast.ON.get("reuse_refine") and rank1), deadline=deadline)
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
    if results and "fine_m" in results[-1]:
        out["fine_search_m"] = results[-1]["fine_m"]   # the last checked candidate's window (rank1: the winner's)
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
                         lim, min_score, recheck_margin, h_scale_from)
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
                         lim, min_score, recheck_margin, h_scale_from)
    info["winner_final"] = _winner_log(b, cands)
    est = b["est"]
    need_crop = not np.isfinite(b.get("crop_max_m", np.inf))   # lazy crop: not measured for this candidate yet
    if refine or need_crop:  # tilt + position refinement for the winner only (+ its crop test if still missing)
        Fb = frame_fn(b["ne"])
        fine_b = h_scaled(fine_m, Fb.h, h_scale_from, Fb.cam.fx)   # tile_hscale: refinement window + acceptance
        # same window + frame as the winner's precise check -> its best turn/scale try wins again: try only that one
        # (identical answer). A re-check winner: full turn walk.
        wr, ws = b.get("fine_rot", np.nan), b.get("fine_scale", np.nan)
        same = np.isfinite(wr) and np.isfinite(ws)
        if same and "_d" in b and rank1:
            # FAST reuse_refine: the window, flattened frame and features of the winner's precise check are still
            # here (the re-check did not move it) -> same numbers as the one-try localize_dense below, nothing re-read
            d = finish_from_state(b["_d"], crop=bool(need_crop), refine=bool(refine), ground_z_fn=ground_z_fn)
        else:
            d = localize_dense(Fb, ref_sampler, b["ne"], Fb.h / Fb.cam.fx, search_m=fine_b,
                               max_off_nadir_deg=max_off_nadir_deg, rotations=(float(wr),) if same else rotations,
                               scales=(float(ws),) if same else tuple(scales), crop_test=bool(need_crop),
                               feat=features, refine=bool(refine), try_search=try_search, ground_z_fn=ground_z_fn)
        shift = float(np.hypot(d["est_n"] - est[0], d["est_e"] - est[1])) if d.get("success") else np.nan
        accepted = bool(d.get("success")) and shift <= fine_b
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
