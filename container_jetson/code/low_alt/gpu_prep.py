# low_alt 1.0.0 (2026-12-04). Ported from p1_pipeline (aquibvishesh @ 4f7a57d) code/geoloc/gpu_prep.py; changed: geoloc -> low_alt in comments only.
"""GPU version of sat_tiles.tile_to_samf_px, for building the satellite tile banks from scratch.

Why: in q02_tiles.py every tile used to go through one CPU thread (read, np.percentile over millions of pixels, cv2
resize) while the GPU waited for the embedder's next batch. Here the per-tile pixel work (valid mask, 1st-99th
percentile, stretch, no-data fill, area pooling to 256) runs on the GPU, so the CPU side is only map reading
(which q02_tiles.py spreads over reader threads).

It computes the SAME numbers as the CPU path, not an approximation:

  percentile   sort the valid values and interpolate linearly between the two order statistics, which is
               np.percentile's default method.
  resize       cv2.INTER_AREA is an area-weighted average. For a downscale by s = n_in / n_out each output pixel i
               averages the source interval [i s, (i + 1) s) with every source pixel weighted by its overlap
               with it. That is a separable linear map, so out = Wy @ img @ Wx^T with exact overlap weights.
               (torch's own "area" mode is adaptive_avg_pool2d, whose windows differ for non-integer ratios,
               so it is NOT used.)
  matmuls      full fp32 (TF32 is left off), accumulation order differs from cv2: expect ~1e-6 differences.

Scope (anything else falls back to the CPU function, loudly decided by the caller):
  - TAD off only (GEOLOC_TAD=off, how every real run was scored): no TAD pass is applied here.
  - tiles at least SAMF_PX on both sides (a downscale only), and at most MAX_PIXELS in total.
  - GEOLOC_THERMAL_CLAHE must be off (it never applies to satellite tiles in the current code, but is refused
    here so a future change cannot silently diverge).

eval/q02_gpu_parity.py measures GPU against CPU on real tiles; run it before trusting a bank built with this.

torch is imported inside the functions (see low_alt/__init__.py).
"""
import os

import numpy as np

from . import sat_tiles, uav_query

SAMF_PX = uav_query.SAMF_PX
# A window above this many pixels stays on the CPU path. Peak GPU memory is about 13 bytes per pixel (float32
# window, no-data mask, the valid values and their sorted copy); newD1's largest level (3620 m at 0.28 m/px) is
# ~167 M px, i.e. ~2.2 GB. GEOLOC_GPU_PREP_MAX_PX overrides it for smaller or bigger cards.
MAX_PIXELS = int(os.environ.get("GEOLOC_GPU_PREP_MAX_PX", 250_000_000))

_W = {}                            # (device, n_in) -> overlap-weight matrix (SAMF_PX x n_in), float32


def supported(tad, device):
    """(ok, reason). GPU prep needs CUDA, no TAD model and the plain stretch."""
    import torch
    if tad is not None:
        return False, "a TAD model is loaded (GEOLOC_TAD is not 'off')"
    if os.environ.get("GEOLOC_THERMAL_CLAHE") == "1":
        return False, "GEOLOC_THERMAL_CLAHE=1"
    if not torch.cuda.is_available() or not str(device).startswith("cuda"):
        return False, "CUDA is not available"
    return True, ""


def area_weights(n_in, device, n_out=SAMF_PX):
    """(n_out, n_in) matrix W with W[i, j] = overlap of source pixel j with [i s, (i + 1) s), divided by s,
    s = n_in / n_out. Rows sum to 1: cv2.resize(..., INTER_AREA) as a matrix."""
    import torch
    key = (str(device), n_in, n_out)
    if key not in _W:
        s = n_in / n_out
        j = torch.arange(n_in, dtype=torch.float64, device=device)[None, :]
        lo = torch.arange(n_out, dtype=torch.float64, device=device)[:, None] * s
        hi = lo + s
        ov = (torch.minimum(j + 1.0, hi) - torch.maximum(j, lo)).clamp_min(0.0)
        _W[key] = (ov / s).to(torch.float32)
        if len(_W) > 64:                                     # a handful of distinct tile sizes per run
            _W.pop(next(iter(_W)))
    return _W[key]


def _percentiles(sorted_vals, qs):
    """np.percentile(..., method='linear') on an ascending 1-D tensor; qs in [0, 100]. float64 index maths."""
    import torch
    n = sorted_vals.numel()
    out = []
    for q in qs:
        pos = (n - 1) * q / 100.0
        i0 = int(np.floor(pos))
        i1 = min(i0 + 1, n - 1)
        g = pos - i0
        a, b = sorted_vals[i0].double(), sorted_vals[i1].double()
        out.append(float(a + (b - a) * g))
    return out


def _to_gpu_float(win, device):
    """The window as a float32 CUDA tensor. uint16 goes over the bus as-is (half the bytes of float32) and is
    widened on the GPU: reinterpreted as int16, widened to int32, masked with 0xFFFF, which restores every
    uint16 value exactly (no torch uint16 arithmetic needed)."""
    import torch
    win = np.ascontiguousarray(win)
    if win.dtype == np.uint16:
        t = torch.from_numpy(win.view(np.int16)).to(device, non_blocking=True)
        t = t.to(torch.int32)
        t &= 0xFFFF
        return t.to(torch.float32)
    return torch.from_numpy(win.astype(np.float32)).to(device, non_blocking=True)


def tile_to_samf_px_gpu(win, nodata, device="cuda"):
    """One map window -> (256 x 256 float32 numpy in [0, 1], valid_frac), or (None, valid_frac) when more than half
    is no-data. `win` is the window as read from the map (uint16, or any numeric dtype).

    Mirrors sat_tiles.tile_to_samf_px -> uav_query.to_samf_px with tad=None:
        valid = win != nodata  (or win > 0 without a nodata value)
        y = clip((x - p1) / max(p99 - p1, 1e-6), 0, 1) over the valid pixels; no-data := mean(y[valid])
        out = INTER_AREA(y, 256 x 256);  m = INTER_AREA(valid, 256 x 256) >= 0.5;  out[~m] = 0
    Works in place on the big tensor to keep the peak near 13 bytes per pixel.
    """
    import torch
    h, w = win.shape
    t = _to_gpu_float(win, device)
    valid = (t != float(nodata)) if nodata is not None else (t > 0)
    n_valid = int(valid.sum())
    frac = n_valid / float(h * w)
    if frac < sat_tiles.MIN_VALID or n_valid == 0:
        return None, frac
    vals = torch.sort(t[valid]).values
    lo, hi = _percentiles(vals, (1.0, 99.0))
    del vals
    t.sub_(lo).div_(max(hi - lo, 1e-6)).clamp_(0.0, 1.0)                       # y, in place
    mean = float(torch.where(valid, t, torch.zeros_like(t)).sum(dtype=torch.float64)) / n_valid
    t.masked_fill_(~valid, mean)
    Wy, Wx = area_weights(h, device), area_weights(w, device)
    out = Wy @ t @ Wx.T
    del t
    m = (Wy @ valid.to(torch.float32) @ Wx.T) >= 0.5
    out = torch.where(m, out, torch.zeros_like(out))
    return out.cpu().numpy().astype(np.float32), frac


def usable(win_shape):
    """True when GPU prep applies to a window of this shape (a pure downscale, within the size cap)."""
    h, w = win_shape
    return h >= SAMF_PX and w >= SAMF_PX and h * w <= MAX_PIXELS
