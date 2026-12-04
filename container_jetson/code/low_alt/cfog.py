# low_alt 1.0.0 (2026-12-04). Ported from p1_pipeline (aquibvishesh @ 4f7a57d) code/geoloc/cfog.py; changed: geoloc -> low_alt in comments only.
"""CFOG rerank: check a retrieved tile's layout, not just its content, and
refine where the frame actually sits.

Ported from new_pipeline (pipeline_a/rerank.py and cfog_gpu.py), with the
map reader replaced: this evaluation's map is two Cartosat scenes, so a
window is composed from whichever scene has data (read_box below).

CFOG = channel features of oriented gradients: N_ORI gradient-orientation
channels, taken modulo 180 degrees, so a dark-on-bright edge and a
bright-on-dark edge land in the same channel. That is what makes it usable
across thermal and panchromatic, where SAMF's content similarity is weak.

For each candidate a map window of (1 + 2 x margin) x tile side is read at
the query's working resolution, the query's CFOG map is slid over the
window's, and the masked normalised correlation gives

    peak   best match score (the layout has to agree, not just the content)
    psr    peak-to-sidelobe ratio: how unique that peak is
    shift  where the peak is, which moves the candidate onto the true
           position with sub-tile precision

Candidates are then re-sorted by a mix of the descriptor score and the
peak. `margin` is what bounds the refinement: a candidate more than
margin x tile side from the truth cannot be rescued.

cv2, torch and rasterio are imported inside the functions (see
low_alt/__init__.py).
"""
import numpy as np

N_ORI = 9


# ------------------------------------------------------------------ features and correlation (CPU, OpenCV)
def cfog(grey, sigma=1.5, chan="soft", grad="sobel", norm=True, osmooth=True):
    """Channel features of oriented gradients: (N_ORI, H, W) float32.

    sigma    spatial Gaussian (px); the paper's best is 0.8
    chan     "soft": gradient magnitude soft-binned into N_ORI orientation bins over 0-180 deg;
             "abs":  |cos(t) gx + sin(t) gy| per orientation t (the paper's eq. 2)
    grad     "sobel" (3x3) or "diff" ([-1, 0, 1], as in the paper)
    norm     unit L2 norm per pixel (not in the paper)
    osmooth  [1, 2, 1] / 4 smoothing across orientations (the paper's Z-direction kernel)
    """
    import cv2
    g = grey.astype(np.float32)
    if grad == "sobel":
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    else:
        k = np.array([[-1, 0, 1]], np.float32)
        gx = cv2.filter2D(g, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
        gy = cv2.filter2D(g, cv2.CV_32F, k.T, borderType=cv2.BORDER_REFLECT)
    F = np.zeros((N_ORI,) + g.shape, np.float32)
    if chan == "soft":
        mag = np.sqrt(gx * gx + gy * gy)
        ang = np.mod(np.arctan2(gy, gx), np.pi) / np.pi * N_ORI        # orientation mod 180 deg -> polarity-safe
        lo = np.floor(ang).astype(int) % N_ORI
        w = ang - np.floor(ang)
        for b in range(N_ORI):                                         # soft-assign magnitude to two bins
            F[b] = mag * ((lo == b) * (1 - w) + (((lo + 1) % N_ORI) == b) * w)
    else:
        for b in range(N_ORI):
            t = np.pi * b / N_ORI
            F[b] = np.abs(np.cos(t) * gx + np.sin(t) * gy)
    for b in range(N_ORI):
        F[b] = cv2.GaussianBlur(F[b], (0, 0), sigma)
    if osmooth:
        F = 0.25 * np.roll(F, 1, 0) + 0.5 * F + 0.25 * np.roll(F, -1, 0)   # across orientation (circular)
    if norm:
        F /= np.sqrt((F * F).sum(0, keepdims=True)) + 1e-3 * (F.max() + 1e-6)
    return F


def correlate(Fq, Fw, mask=None, score="ncc"):
    """Normalised cross-correlation of the query features over every valid
    offset in the window.

    mask (hq, wq): query pixels to use (masked NCC: means and energies over
    the mask only); None = all. score "ncc" (default) or "corr", the
    paper's plain correlation sum(Fq * Fw) divided by the pixel count.
    Returns the score surface (Hw - Hq + 1, Ww - Wq + 1); NCC is in [-1, 1].
    """
    import cv2
    C, hq, wq = Fq.shape
    _, hw, ww = Fw.shape
    M = np.ones((hq, wq), np.float32) if mask is None else mask.astype(np.float32)
    npx = float(M.sum())
    if score == "corr":
        out = np.zeros((hw - hq + 1, ww - wq + 1), np.float32)
        for c in range(C):
            out += cv2.matchTemplate(Fw[c], Fq[c] * M, cv2.TM_CCORR)
        return out / npx
    q = (Fq - (Fq * M).sum(axis=(1, 2), keepdims=True) / npx) * M
    qn = np.sqrt((q * q).sum())
    num = np.zeros((hw - hq + 1, ww - wq + 1), np.float32)
    var = np.zeros_like(num)
    for c in range(C):
        num += cv2.matchTemplate(Fw[c], q[c], cv2.TM_CCORR)            # q is zero-mean on the mask
        s1 = cv2.matchTemplate(Fw[c], M, cv2.TM_CCORR)
        s2 = cv2.matchTemplate(Fw[c] * Fw[c], M, cv2.TM_CCORR)
        var += s2 - s1 * s1 / npx                                      # window energy around its own mean
    return num / (qn * np.sqrt(np.maximum(var, 1e-6)) + 1e-6)


def psr(surf, excl=5):
    """Peak-to-sidelobe ratio: (peak - mean of the rest) / std of the rest,
    with a box around the peak left out. Returns (psr, (row, col))."""
    r, c = np.unravel_index(np.argmax(surf), surf.shape)
    m = np.ones_like(surf, bool)
    m[max(0, r - excl):r + excl + 1, max(0, c - excl):c + excl + 1] = False
    side = surf[m]
    return float((surf[r, c] - side.mean()) / (side.std() + 1e-6)), (int(r), int(c))


# -------------------------------------------------------------------------------- features and NCC on the GPU
def cfog_t(grey, sigma=1.5, chan="soft", grad="sobel", norm=True, osmooth=True):
    """grey (B, H, W) float32 tensor -> (B, N_ORI, H, W). Same maths as
    cfog(): reflect-101 padding and OpenCV's Gaussian kernel size, so the
    two paths agree up to float rounding."""
    import math

    import cv2
    import torch
    import torch.nn.functional as Fn
    B, H, W = grey.shape
    x = grey[:, None]
    dev = x.device
    if grad == "sobel":
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=dev)
        xp = Fn.pad(x, (1, 1, 1, 1), mode="reflect")
        gx = Fn.conv2d(xp, kx[None, None])[:, 0]
        gy = Fn.conv2d(xp, kx.T.contiguous()[None, None])[:, 0]
    else:
        kx = torch.tensor([[-1, 0, 1]], dtype=torch.float32, device=dev)
        gx = Fn.conv2d(Fn.pad(x, (1, 1, 0, 0), mode="reflect"), kx[None, None])[:, 0]
        gy = Fn.conv2d(Fn.pad(x, (0, 0, 1, 1), mode="reflect"), kx.T.contiguous()[None, None])[:, 0]
    if chan == "soft":
        mag = torch.sqrt(gx * gx + gy * gy)
        ang = torch.remainder(torch.atan2(gy, gx), math.pi) / math.pi * N_ORI
        lo = torch.floor(ang)
        w = ang - lo
        lo = lo.long() % N_ORI
        Fo = torch.zeros(B, N_ORI, H, W, device=dev)
        Fo.scatter_add_(1, lo[:, None], (mag * (1 - w))[:, None])
        Fo.scatter_add_(1, ((lo + 1) % N_ORI)[:, None], (mag * w)[:, None])
    else:
        t = torch.arange(N_ORI, device=dev, dtype=torch.float32) * math.pi / N_ORI
        Fo = torch.abs(torch.cos(t)[None, :, None, None] * gx[:, None]
                       + torch.sin(t)[None, :, None, None] * gy[:, None])
    k = int(round(sigma * 4 * 2 + 1)) | 1                              # OpenCV's size rule for float images
    g = torch.as_tensor(cv2.getGaussianKernel(k, sigma).ravel(), dtype=torch.float32, device=dev)
    p = k // 2
    y = Fo.reshape(B * N_ORI, 1, H, W)
    y = Fn.conv2d(Fn.pad(y, (p, p, 0, 0), mode="reflect"), g.view(1, 1, 1, k))
    y = Fn.conv2d(Fn.pad(y, (0, 0, p, p), mode="reflect"), g.view(1, 1, k, 1))
    Fo = y.reshape(B, N_ORI, H, W)
    if osmooth:
        Fo = 0.25 * torch.roll(Fo, 1, 1) + 0.5 * Fo + 0.25 * torch.roll(Fo, -1, 1)
    if norm:
        mx = Fo.amax(dim=(1, 2, 3), keepdim=True)
        Fo = Fo / (torch.sqrt((Fo * Fo).sum(1, keepdim=True)) + 1e-3 * (mx + 1e-6))
    return Fo


def _smooth(n):
    """Smallest integer >= n whose only prime factors are 2, 3, 5 and 7."""
    while True:
        m = n
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def ncc_t(Fq, Fw, mask=None):
    """Masked NCC of one query (C, hq, wq) over a batch of windows
    (B, C, hw, ww) -> (B, hw - hq + 1, ww - wq + 1), by FFT."""
    import torch
    import torch.nn.functional as Fn
    C, hq, wq = Fq.shape
    M = torch.ones(hq, wq, device=Fq.device) if mask is None else mask.float()
    npx = M.sum()
    q = (Fq - (Fq * M).sum((1, 2), keepdim=True) / npx) * M
    qn = torch.sqrt((q * q).sum())
    hw, ww = Fw.shape[2:]
    oh, ow = hw - hq + 1, ww - wq + 1
    # cross-correlation by FFT at the window size: the valid part (oh x ow) has no wrap-around
    import os
    if os.environ.get("GEOLOC_OPT_FFT", "0") != "0":                   # off by default: no measurable gain on the dev laptop (isolated 1 Dec 2026)
        # latency: transform at the next size made of the factors 2, 3, 5, 7 (cuFFT's fast sizes). Zero padding beyond the window leaves the
        # valid part (oh x ow) unchanged: no wrap-around there at either size.
        H2, W2 = _smooth(hw), _smooth(ww)
    else:
        H2, W2 = hw, ww
    pad = lambda t: Fn.pad(t, (0, W2 - wq, 0, H2 - hq))
    FW = torch.fft.rfft2(Fw, s=(H2, W2))                               # (B, C, H2, W2/2+1); s= zero-pads at the end
    FQ = torch.fft.rfft2(pad(q))
    FM = torch.fft.rfft2(pad(M))
    num = torch.fft.irfft2((FW * FQ.conj()).sum(1), s=(H2, W2))[:, :oh, :ow]
    s1 = torch.fft.irfft2(FW * FM.conj(), s=(H2, W2))[..., :oh, :ow]   # per channel
    s2 = torch.fft.irfft2(torch.fft.rfft2((Fw * Fw).sum(1), s=(H2, W2)) * FM.conj(), s=(H2, W2))[:, :oh, :ow]
    var = s2 - (s1 * s1).sum(1) / npx
    return num / (qn * torch.sqrt(torch.clamp(var, min=1e-6)) + 1e-6)


# ------------------------------------------------------------------------------------------- the map window
def read_box(srcs, e0, n0, e1, n1, w, h, min_cov=0.05, oversample=2.0):
    """North-up map box [e0, e1] x [n0, n1] (UTM metres) as w x h grey
    pixels in [0, 1], stretched over the 1st-99th percentile of the pixels
    that exist; everything outside the map, or no-data, stays 0 so it adds
    no gradients. Returns (grey, covered mask) or (None, None) when less
    than min_cov of the box has data.

    The scenes are tried in order and the first one with data at a pixel
    wins, so the seam is covered the same way q02_tiles.py covers it.
    """
    import cv2
    from rasterio.windows import Window, from_bounds
    from rasterio.enums import Resampling
    gx, gy = (e1 - e0) / w, (n1 - n0) / h
    out = np.zeros((h, w), np.float32)
    cov = np.zeros((h, w), bool)
    for src in srcs:
        b = src.bounds
        ce0, cn0, ce1, cn1 = max(e0, b.left), max(n0, b.bottom), min(e1, b.right), min(n1, b.top)
        c0, c1 = max(0, int(np.ceil((ce0 - e0) / gx))), min(w, int(np.floor((ce1 - e0) / gx)))
        r0, r1 = max(0, int(np.ceil((n1 - cn1) / gy))), min(h, int(np.floor((n1 - cn0) / gy)))
        if c1 - c0 < 1 or r1 - r0 < 1:
            continue
        # a scene may carry shrunk copies (eval/common.PyramidSource, finest first): read the
        # coarsest one whose pixels are still at most half the output pixel, so a wide window
        # costs about as much as a narrow one. At least 2 x 2 copy pixels per output pixel keeps
        # the result close to the exact area mean; with ~1 (a copy only just finer than the
        # output) the correlation with the exact mean fell to ~0.96 on newMap's desert texture.
        # `oversample` (default 2) = how many copy pixels per output pixel, at least; E2b fix 2 runs
        # 1.75 so the 0.56 m copy can serve 1 m windows.
        ds = src
        for lv in getattr(src, "levels", None) or [src]:
            if lv.res[0] <= min(gx, gy) / oversample * 1.0001:
                ds = lv
        win = from_bounds(e0 + c0 * gx, n1 - r1 * gy, e0 + c1 * gx, n1 - r0 * gy, transform=ds.transform)
        # A boundless read goes through a VRT, which (measured on newMap, 21 Nov 2026) does not
        # area-average a pyramid copy: correlation with the exact mean fell to 0.96. The box is
        # already clipped to the scene, so a pyramid copy is read plainly, clipped to its extent;
        # the scene itself keeps the original boundless read.
        boundless = ds is src or not hasattr(src, "levels")
        if not boundless:
            win = win.intersection(Window(0, 0, ds.width, ds.height))
        try:
            img = ds.read(1, window=win, out_shape=(r1 - r0, c1 - c0),
                          resampling=Resampling.average, boundless=boundless, fill_value=ds.nodata or 0)
        except Exception:                                              # noqa: BLE001  (one window never stops a run)
            continue
        ok = img != (ds.nodata if ds.nodata is not None else 0)
        sl = (slice(r0, r1), slice(c0, c1))
        new = ok & ~cov[sl]
        blk = out[sl]
        blk[new] = img[new].astype(np.float32)
        out[sl] = blk
        cov[sl] |= ok
    if cov.mean() < min_cov:
        return None, None
    lo, hi = np.percentile(out[cov], (1, 99))
    g = np.clip((out - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    g[~cov] = 0.0
    return g, cov


# ------------------------------------------------------------------------------- parallel map reads (E2b fix 1)
class _Src:
    """A scene (and its shrunk copies) reopened for one reader thread: rasterio dataset handles
    must not be shared between threads (rasterio 'Concurrent processing' docs)."""

    def __init__(self, src):
        import rasterio
        lv = getattr(src, "levels", None)
        self.levels = [rasterio.open(d.name) for d in lv] if lv else None
        self.base = self.levels[0] if self.levels else rasterio.open(src.name)

    def __getattr__(self, name):
        return getattr(self.base, name)


_tls = None


def _thread_srcs(srcs):
    """This thread's own handles for `srcs` (opened once per thread, then reused)."""
    global _tls
    import threading
    if _tls is None:
        _tls = threading.local()
    key = tuple(id(s) for s in srcs)
    cache = getattr(_tls, "cache", None)
    if cache is None:
        cache = _tls.cache = {}
    if key not in cache:
        cache[key] = [_Src(s) for s in srcs]
    return cache[key]


# ------------------------------------------------------------------------------------------------ the rerank
class Reranker:
    def __init__(self, srcs, margin=0.25, scale=0.5, cfog_kw=None, score="ncc", subpix=False, device="cpu",
                 read_workers=1, oversample=2.0):
        """srcs: open rasterio datasets, tried in order.
        margin: extra window on each side as a fraction of the tile side; it
        covers the tile stride, and bounds how far a candidate can be moved.
        scale: correlation resolution relative to the query image
        (0.5 = half as many pixels, four times faster).
        cfog_kw: settings passed to cfog(); score: "ncc" | "corr";
        subpix: parabola fit of the peak; device: "cpu" or "cuda" (all the
        candidates of one query in one batch; NCC only).
        read_workers: threads reading the map windows (E2b fix 1; 1 = the original serial reads).
        oversample: passed to read_box (E2b fix 2).
        """
        self.srcs = list(srcs)
        self.margin = margin
        self.scale = scale
        self.cfog_kw = cfog_kw or {}
        self.score = score
        self.subpix = subpix
        self.device = device
        self.read_workers = max(1, int(read_workers))
        self.oversample = oversample
        self._pool = None
        if self.read_workers > 1:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(self.read_workers)
        self.stats = {}
        self.reset_stats()

    def reset_stats(self):
        """Per-frame counters (seconds reading the map, seconds of CFOG + NCC, windows read, windows
        skipped by the time guard)."""
        self.stats.update(t_read=0.0, t_gpu=0.0, n_win=0, n_skipped=0)

    def _read_all(self, cands, he, hn, ww, hw, deadline):
        """Map windows for `cands`, in the given order; with a deadline (E2b fix 5) no new window is
        started after it. Returns [(cand, window)] for the windows with data."""
        import time
        box = lambda c: (c["centre_e"] - he, c["centre_n"] - hn, c["centre_e"] + he, c["centre_n"] + hn)  # noqa: E731
        out, skipped = [], 0
        if self._pool is None:
            for c in cands:
                if deadline is not None and time.perf_counter() > deadline:
                    skipped += 1
                    continue
                win, _ = read_box(self.srcs, *box(c), ww, hw, oversample=self.oversample)
                if win is not None:
                    out.append((c, win))
        else:
            def job(c):
                if deadline is not None and time.perf_counter() > deadline:
                    return c, None, True
                win, _ = read_box(_thread_srcs(self.srcs), *box(c), ww, hw, oversample=self.oversample)
                return c, win, False
            for c, win, late in self._pool.map(job, cands):            # map keeps the input order
                skipped += late
                if win is not None:
                    out.append((c, win))
        self.stats["n_skipped"] += skipped
        return out

    def __call__(self, cands, q_grey, w_desc=0.5, q_mask=None, q_gsd=None, deadline=None):
        """cands: dicts with centre_e/centre_n (where the query's centre
        would sit), tile_side and score. q_grey: the north-up query centred
        on that point, in [0, 1]. q_gsd: its metres per pixel (the default
        assumes the query is the tile square itself). q_mask: True where the
        query is real ground, so the frame's edge adds no gradients.

        Returns the candidates with peak, psr, shift_m, a refined
        centre_e/centre_n and a `rerank` score, best first. The input
        centre is kept as centre0_e/centre0_n.
        """
        import cv2
        if not cands:
            return cands
        side = cands[0]["tile_side"]
        q_gsd = side / q_grey.shape[0] if q_gsd is None else q_gsd
        gsd = q_gsd / self.scale
        hq = max(8, int(round(q_grey.shape[0] * q_gsd / gsd)))
        wq = max(8, int(round(q_grey.shape[1] * q_gsd / gsd)))
        qs = cv2.resize(q_grey.astype(np.float32), (wq, hq), interpolation=cv2.INTER_AREA)
        M = None
        if q_mask is not None:                                         # drop the frame edge's artificial gradients
            M = cv2.resize(q_mask.astype(np.uint8), (wq, hq), interpolation=cv2.INTER_NEAREST)
            M = cv2.erode(M, np.ones((7, 7), np.uint8)) > 0
            if M.sum() < 0.1 * M.size:
                M = None
        he, hn = wq * gsd / 2 + self.margin * side, hq * gsd / 2 + self.margin * side
        ww, hw = int(round(2 * he / gsd)), int(round(2 * hn / gsd))
        import time
        t0 = time.perf_counter()
        wins = self._read_all(cands, he, hn, ww, hw, deadline)
        t1 = time.perf_counter()
        self.stats["t_read"] += t1 - t0
        self.stats["n_win"] += len(wins)
        if not wins:
            return cands
        if self.device != "cpu":                                       # batched on the GPU
            import torch
            if self.score != "ncc":
                raise ValueError("the GPU path implements NCC only")
            with torch.no_grad():
                Fq_t = cfog_t(torch.from_numpy(qs)[None].to(self.device), **self.cfog_kw)[0]
                Mt = None if M is None else torch.from_numpy(M).to(self.device)
                surfs = []
                for i in range(0, len(wins), 64):
                    Wt = torch.from_numpy(np.stack([w for _, w in wins[i:i + 64]])).to(self.device)
                    surfs += list(ncc_t(Fq_t, cfog_t(Wt, **self.cfog_kw), Mt).float().cpu().numpy())
        else:
            Fq = cfog(qs, **self.cfog_kw)
            surfs = [correlate(Fq, cfog(win, **self.cfog_kw), M, self.score) for _, win in wins]
        self.stats["t_gpu"] += time.perf_counter() - t1
        out = []
        for (c, _), surf in zip(wins, surfs):
            e, n = c["centre_e"], c["centre_n"]
            p, (r, cc) = psr(surf)
            dc = dr = 0.0
            if self.subpix:                                            # parabola through the peak's neighbours
                if 0 < cc < surf.shape[1] - 1:
                    a, b_, d_ = surf[r, cc - 1], surf[r, cc], surf[r, cc + 1]
                    dc = float(np.clip(0.5 * (a - d_) / (a - 2 * b_ + d_ - 1e-9), -0.5, 0.5))
                if 0 < r < surf.shape[0] - 1:
                    a, b_, d_ = surf[r - 1, cc], surf[r, cc], surf[r + 1, cc]
                    dr = float(np.clip(0.5 * (a - d_) / (a - 2 * b_ + d_ - 1e-9), -0.5, 0.5))
            # the best placement's centre, as an offset from the window centre (north up: row down = south)
            off_c = (cc + dc + (wq - 1) / 2) - (ww - 1) / 2
            off_r = (r + dr + (hq - 1) / 2) - (hw - 1) / 2
            de, dn = off_c * gsd, -off_r * gsd
            d = dict(c)
            d.update(peak=float(surf[r, cc]), psr=p, shift_m=float(np.hypot(de, dn)),
                     centre0_e=e, centre0_n=n, centre_e=e + de, centre_n=n + dn)
            out.append(d)
        s = np.array([d["score"] for d in out], float)
        pk = np.array([d["peak"] for d in out], float)
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
        for d, v in zip(out, w_desc * z(s) + (1 - w_desc) * z(pk)):
            d["rerank"] = float(v)
        out.sort(key=lambda d: -d["rerank"])
        return out
