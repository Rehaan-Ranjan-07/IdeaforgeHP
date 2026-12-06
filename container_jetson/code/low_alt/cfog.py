"""CFOG rerank: check the layout of a retrieved tile, not only its content, and refine the frame's position.

CFOG = channel features of oriented gradients: N_ORI orientation channels taken modulo 180 degrees, so
dark-on-bright and bright-on-dark edges share a channel. This makes it usable across thermal and
panchromatic images, where SAMF's content similarity is weak.

For each candidate a map window of (1 + 2 x margin) x tile side is read at the query's working resolution
(read_box composes it from whichever scene has data), the query's CFOG map is slid over the window's, and
the masked NCC gives

    peak   best match score
    psr    peak-to-sidelobe ratio (uniqueness of the peak)
    shift  peak location, which moves the candidate onto the true position with sub-tile precision

Candidates are re-sorted by a mix of descriptor score and peak. `margin` bounds the refinement: a candidate
more than margin x tile side from the true position cannot be recovered.

cv2, torch and rasterio are imported inside functions (see low_alt/__init__.py).
"""
import numpy as np

N_ORI = 9


def cfog(grey, sigma=1.5, chan="soft", grad="sobel", norm=True, osmooth=True):
    """Return the channel features of oriented gradients of `grey`: (N_ORI, H, W) float32.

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
        ang = np.mod(np.arctan2(gy, gx), np.pi) / np.pi * N_ORI        # Modulo 180 deg: independent of edge polarity.
        lo = np.floor(ang).astype(int) % N_ORI
        w = ang - np.floor(ang)
        for b in range(N_ORI):                                         # Soft assignment to two bins.
            F[b] = mag * ((lo == b) * (1 - w) + (((lo + 1) % N_ORI) == b) * w)
    else:
        for b in range(N_ORI):
            t = np.pi * b / N_ORI
            F[b] = np.abs(np.cos(t) * gx + np.sin(t) * gy)
    for b in range(N_ORI):
        F[b] = cv2.GaussianBlur(F[b], (0, 0), sigma)
    if osmooth:
        F = 0.25 * np.roll(F, 1, 0) + 0.5 * F + 0.25 * np.roll(F, -1, 0)   # Across orientations (circular).
    if norm:
        F /= np.sqrt((F * F).sum(0, keepdims=True)) + 1e-3 * (F.max() + 1e-6)
    return F


def correlate(Fq, Fw, mask=None, score="ncc"):
    """Return the cross-correlation of the query features over every valid offset in the window.

    mask (hq, wq): query pixels to use (means/energies over the mask only); None = all.
    score: "ncc" or "corr" (the paper's sum(Fq * Fw) / pixel count).
    Returns the (Hw - Hq + 1, Ww - Wq + 1) surface; NCC is in [-1, 1].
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
        num += cv2.matchTemplate(Fw[c], q[c], cv2.TM_CCORR)            # q has zero mean on the mask.
        s1 = cv2.matchTemplate(Fw[c], M, cv2.TM_CCORR)
        s2 = cv2.matchTemplate(Fw[c] * Fw[c], M, cv2.TM_CCORR)
        var += s2 - s1 * s1 / npx                                      # Window energy about its own mean.
    return num / (qn * np.sqrt(np.maximum(var, 1e-6)) + 1e-6)


def psr(surf, excl=5):
    """Return (psr, (row, col)): the peak-to-sidelobe ratio (peak - mean of rest) / std of rest, excluding a box around the
    peak, and the peak position."""
    r, c = np.unravel_index(np.argmax(surf), surf.shape)
    m = np.ones_like(surf, bool)
    m[max(0, r - excl):r + excl + 1, max(0, c - excl):c + excl + 1] = False
    side = surf[m]
    return float((surf[r, c] - side.mean()) / (side.std() + 1e-6)), (int(r), int(c))


def cfog_t(grey, sigma=1.5, chan="soft", grad="sobel", norm=True, osmooth=True):
    """GPU version of cfog(): (B, H, W) -> (B, N_ORI, H, W).

    Reflect-101 padding and OpenCV's Gaussian kernel size reproduce the CPU path up to float rounding."""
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
    k = int(round(sigma * 4 * 2 + 1)) | 1                              # OpenCV's kernel size rule for float images.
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
    """Return the masked NCC (via FFT) of one query (C, hq, wq) over windows (B, C, hw, ww): (B, hw - hq + 1, ww - wq + 1)."""
    import torch
    import torch.nn.functional as Fn
    C, hq, wq = Fq.shape
    M = torch.ones(hq, wq, device=Fq.device) if mask is None else mask.float()
    npx = M.sum()
    q = (Fq - (Fq * M).sum((1, 2), keepdim=True) / npx) * M
    qn = torch.sqrt((q * q).sum())
    hw, ww = Fw.shape[2:]
    oh, ow = hw - hq + 1, ww - wq + 1
    import os
    if os.environ.get("GEOLOC_OPT_FFT", "0") != "0":                   # Off by default: no measurable gain.
        # Next 2/3/5/7-smooth size (cuFFT fast sizes); zero padding leaves the valid part (oh x ow) unwrapped.
        H2, W2 = _smooth(hw), _smooth(ww)
    else:
        H2, W2 = hw, ww
    pad = lambda t: Fn.pad(t, (0, W2 - wq, 0, H2 - hq))
    FW = torch.fft.rfft2(Fw, s=(H2, W2))                               # s= zero-pads at the end.
    FQ = torch.fft.rfft2(pad(q))
    FM = torch.fft.rfft2(pad(M))
    num = torch.fft.irfft2((FW * FQ.conj()).sum(1), s=(H2, W2))[:, :oh, :ow]
    s1 = torch.fft.irfft2(FW * FM.conj(), s=(H2, W2))[..., :oh, :ow]   # Per channel.
    s2 = torch.fft.irfft2(torch.fft.rfft2((Fw * Fw).sum(1), s=(H2, W2)) * FM.conj(), s=(H2, W2))[:, :oh, :ow]
    var = s2 - (s1 * s1).sum(1) / npx
    return num / (qn * torch.sqrt(torch.clamp(var, min=1e-6)) + 1e-6)


def read_box(srcs, e0, n0, e1, n1, w, h, min_cov=0.05, oversample=2.0):
    """Return the north-up map box [e0, e1] x [n0, n1] (UTM m) as a w x h grey image in [0, 1].

    Stretched over the 1st-99th percentile of the pixels with data; outside the map and on no-data it stays 0 (no gradients).
    Returns (grey, covered mask), or (None, None) when under min_cov of the box has data.
    Scenes are tried in order and the first with data at a pixel wins, matching q02_tiles.py.

    Implemented as compose_box (raw area means) followed by stretch_box (the stretch); both are shared with the
    precomputed map ladder (ladder.py), so the ladder composes and stretches the same way.
    """
    out, cov = compose_box(srcs, e0, n0, e1, n1, w, h, oversample)
    return stretch_box(out, cov, min_cov)


def stretch_box(out, cov, min_cov=0.05):
    """Apply read_box's stretch to a composed box: (grey in [0, 1], cov), or (None, None) below min_cov coverage."""
    if cov.mean() < min_cov:
        return None, None
    lo, hi = np.percentile(out[cov], (1, 99))
    g = np.clip((out - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    g[~cov] = 0.0
    return g, cov


def compose_box(srcs, e0, n0, e1, n1, w, h, oversample=2.0):
    """Return the raw part of read_box: (area means float32 (h, w), covered mask); the first scene with data wins, 0 elsewhere."""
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
        # Scenes may carry shrunk copies (PyramidSource, finest first): read the coarsest one whose pixels are
        # at most 1/oversample of the output pixel. Fewer than ~2 copy pixels per output pixel drifts from the
        # exact area mean (correlation fell to ~0.96 on desert texture).
        ds = src
        for lv in getattr(src, "levels", None) or [src]:
            if lv.res[0] <= min(gx, gy) / oversample * 1.0001:
                ds = lv
        win = from_bounds(e0 + c0 * gx, n1 - r1 * gy, e0 + c1 * gx, n1 - r0 * gy, transform=ds.transform)
        # A boundless read goes through a VRT, which does not area-average a pyramid copy (correlation fell
        # to 0.96). The box is already clipped to the scene, so pyramid copies are read plainly.
        boundless = ds is src or not hasattr(src, "levels")
        if not boundless:
            win = win.intersection(Window(0, 0, ds.width, ds.height))
        try:
            img = ds.read(1, window=win, out_shape=(r1 - r0, c1 - c0),
                          resampling=Resampling.average, boundless=boundless, fill_value=ds.nodata or 0)
        except Exception:                                              # noqa: BLE001  (a failed window read never stops a run)
            continue
        ok = img != (ds.nodata if ds.nodata is not None else 0)
        sl = (slice(r0, r1), slice(c0, c1))
        new = ok & ~cov[sl]
        blk = out[sl]
        blk[new] = img[new].astype(np.float32)
        out[sl] = blk
        cov[sl] |= ok
    return out, cov


class _Src:
    """A scene and its shrunk copies reopened per reader thread; rasterio handles are not thread-safe."""

    def __init__(self, src):
        import rasterio
        lv = getattr(src, "levels", None)
        self.levels = [rasterio.open(d.name) for d in lv] if lv else None
        self.base = self.levels[0] if self.levels else rasterio.open(src.name)

    def __getattr__(self, name):
        return getattr(self.base, name)


_tls = None


def _thread_srcs(srcs):
    """Return this thread's cached handles for `srcs`."""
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


class Reranker:
    """CFOG rerank of retrieval candidates (see the module docstring)."""

    def __init__(self, srcs, margin=0.25, scale=0.5, cfog_kw=None, score="ncc", subpix=False, device="cpu",
                 read_workers=1, oversample=2.0, ladder=None, ladder_mode="off"):
        """srcs: open rasterio datasets, tried in order.
        margin: extra window per side as a fraction of the tile side; bounds how far a candidate can move.
        scale: correlation resolution relative to the query image (0.5 = a quarter of the pixels).
        cfog_kw: passed to cfog(); score: "ncc" | "corr"; subpix: parabola fit of the peak.
        device: "cpu" or "cuda" (one batch per query; NCC only).
        read_workers: map-read threads (1 = serial). oversample: passed to read_box.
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
        # 1.2.0: precomputed map ladder (ladder.py). "off" = the original reads; "grey" = windows cropped from the
        # ladder's grey levels (read replaced); "cfog" = the ladder's precomputed CFOG (read and map-side cfog_t replaced).
        # A call whose pixel size has no level within one ladder step falls back to the original reads.
        if ladder_mode not in ("off", "grey", "cfog"):
            raise ValueError(f"ladder_mode must be off, grey or cfog: {ladder_mode!r}")
        self.ladder = ladder if ladder_mode != "off" else None
        self.ladder_mode = ladder_mode if ladder is not None else "off"
        self._pool = None
        if self.read_workers > 1:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(self.read_workers)
        self.stats = {}
        self.reset_stats()

    def reset_stats(self):
        """Reset per-frame counters: map-read s, CFOG + NCC s, windows read, windows skipped by the deadline."""
        self.stats.update(t_read=0.0, t_gpu=0.0, n_win=0, n_skipped=0, n_ladder=0, src="")

    def _read_all(self, cands, he, hn, ww, hw, deadline):
        """Return [(cand, window)] for the candidates with map data, in order; no new window starts after `deadline`."""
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
            for c, win, late in self._pool.map(job, cands):            # Executor.map keeps the input order.
                skipped += late
                if win is not None:
                    out.append((c, win))
        self.stats["n_skipped"] += skipped
        return out

    def _crop_all(self, cands, g, ww, hw, feats, deadline):
        """Crop windows for `cands` from ladder level g (whole grid pixels), in the given order, with the same deadline
        rule as _read_all. Returns [(cand, window, true centre e, true centre n)] for the windows with data; window is
        grey in [0, 1] (h, w), or the precomputed CFOG (9, h, w) when feats is set."""
        import time
        out, skipped = [], 0
        for c in cands:
            if deadline is not None and time.perf_counter() > deadline:
                skipped += 1
                continue
            if feats:
                win, _cov, ec, nc = self.ladder.crop_cfog(g, c["centre_e"], c["centre_n"], ww, hw)
            else:
                win, _cov, ec, nc = self.ladder.crop(g, c["centre_e"], c["centre_n"], ww, hw)
            if win is not None:
                out.append((c, win, ec, nc))
        self.stats["n_skipped"] += skipped
        return out

    def __call__(self, cands, q_grey, w_desc=0.5, q_mask=None, q_gsd=None, deadline=None):
        """Rerank `cands`: dicts with centre_e/centre_n (where the query centre would sit), tile_side, score.
        q_grey: north-up query in [0, 1] centred there. q_gsd: its m/px (default: the query is the tile square).
        q_mask: True on real ground, so the frame edge adds no gradients.

        Returns candidates with peak, psr, shift_m, refined centre_e/centre_n (input kept as
        centre0_e/centre0_n) and `rerank`, best first.
        """
        import cv2
        if not cands:
            return cands
        side = cands[0]["tile_side"]
        q_gsd = side / q_grey.shape[0] if q_gsd is None else q_gsd
        gsd = q_gsd / self.scale
        g_lad = self.ladder.snap(gsd, self.ladder_mode) if self.ladder is not None else None
        if g_lad is not None:                   # 1.2.0: the ladder level (<= one step coarser); every size follows from it.
            gsd = g_lad
        hq = max(8, int(round(q_grey.shape[0] * q_gsd / gsd)))
        wq = max(8, int(round(q_grey.shape[1] * q_gsd / gsd)))
        qs = cv2.resize(q_grey.astype(np.float32), (wq, hq), interpolation=cv2.INTER_AREA)
        M = None
        if q_mask is not None:                                         # Drop the frame edge's artificial gradients.
            M = cv2.resize(q_mask.astype(np.uint8), (wq, hq), interpolation=cv2.INTER_NEAREST)
            M = cv2.erode(M, np.ones((7, 7), np.uint8)) > 0
            if M.sum() < 0.1 * M.size:
                M = None
        he, hn = wq * gsd / 2 + self.margin * side, hq * gsd / 2 + self.margin * side
        ww, hw = int(round(2 * he / gsd)), int(round(2 * hn / gsd))
        import time
        t0 = time.perf_counter()
        feats = g_lad is not None and self.ladder_mode == "cfog"
        if g_lad is not None:
            wins = self._crop_all(cands, g_lad, ww, hw, feats, deadline)
            self.stats["n_ladder"] += len(wins)
            self.stats["src"] = f"ladder-{self.ladder_mode} {g_lad:.3f} m"
        else:
            wins = [(c, w, c["centre_e"], c["centre_n"]) for c, w in self._read_all(cands, he, hn, ww, hw, deadline)]
            self.stats["src"] = f"read {gsd:.3f} m"
        t1 = time.perf_counter()
        self.stats["t_read"] += t1 - t0
        self.stats["n_win"] += len(wins)
        if not wins:
            return cands
        if self.device != "cpu":                                       # Batched on the GPU.
            import torch
            if self.score != "ncc":
                raise ValueError("the GPU path implements NCC only")
            with torch.no_grad():
                Fq_t = cfog_t(torch.from_numpy(qs)[None].to(self.device), **self.cfog_kw)[0]
                Mt = None if M is None else torch.from_numpy(M).to(self.device)
                surfs = []
                for i in range(0, len(wins), 64):
                    Wt = torch.from_numpy(np.stack([w[1] for w in wins[i:i + 64]])).to(self.device)
                    Fw = Wt if feats else cfog_t(Wt, **self.cfog_kw)        # cfog mode: precomputed features.
                    surfs += list(ncc_t(Fq_t, Fw, Mt).float().cpu().numpy())
        else:
            Fq = cfog(qs, **self.cfog_kw)
            surfs = [correlate(Fq, win if feats else cfog(win, **self.cfog_kw), M, self.score) for _, win, _, _ in wins]
        self.stats["t_gpu"] += time.perf_counter() - t1
        out = []
        for (c, _, ec, nc), surf in zip(wins, surfs):
            e, n = c["centre_e"], c["centre_n"]                       # ec, nc: the window's true centre (= e, n when read).
            p, (r, cc) = psr(surf)
            dc = dr = 0.0
            if self.subpix:                                            # Parabola through the peak's neighbours.
                if 0 < cc < surf.shape[1] - 1:
                    a, b_, d_ = surf[r, cc - 1], surf[r, cc], surf[r, cc + 1]
                    dc = float(np.clip(0.5 * (a - d_) / (a - 2 * b_ + d_ - 1e-9), -0.5, 0.5))
                if 0 < r < surf.shape[0] - 1:
                    a, b_, d_ = surf[r - 1, cc], surf[r, cc], surf[r + 1, cc]
                    dr = float(np.clip(0.5 * (a - d_) / (a - 2 * b_ + d_ - 1e-9), -0.5, 0.5))
            # Placement centre as an offset from the window centre (north-up: row down = south).
            off_c = (cc + dc + (wq - 1) / 2) - (ww - 1) / 2
            off_r = (r + dr + (hq - 1) / 2) - (hw - 1) / 2
            de, dn = off_c * gsd, -off_r * gsd
            d = dict(c)
            d.update(peak=float(surf[r, cc]), psr=p, shift_m=float(np.hypot(ec + de - e, nc + dn - n)),
                     centre0_e=e, centre0_n=n, centre_e=ec + de, centre_n=nc + dn)
            out.append(d)
        s = np.array([d["score"] for d in out], float)
        pk = np.array([d["peak"] for d in out], float)
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
        for d, v in zip(out, w_desc * z(s) + (1 - w_desc) * z(pk)):
            d["rerank"] = float(v)
        out.sort(key=lambda d: -d["rerank"])
        return out
