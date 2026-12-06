"""GPU implementation of sat_tiles.tile_to_samf_px, used to build the satellite tile banks.

The per-tile pixel work (valid mask, 1st-99th percentile, stretch, no-data fill, area pooling to 256)
runs on the GPU; the CPU only reads the map. It computes the same numbers as the CPU path:

  percentile   sort the valid values and interpolate linearly between order statistics (np.percentile default).
  resize       cv2.INTER_AREA is an area-weighted average: for a downscale by s = n_in / n_out each output pixel i
               averages source interval [i s, (i + 1) s), weighted by overlap. That is separable, so
               out = Wy @ img @ Wx^T. torch's "area" mode (adaptive_avg_pool2d) differs for non-integer
               ratios and is not used.
  matmuls      full fp32 (TF32 off); the accumulation order differs from cv2, so differences of ~1e-6 are expected.

Scope (anything else falls back to the CPU function):
  - TAD off only (GEOLOC_TAD=off, as code/preprocess and serve run).
  - tiles of at least SAMF_PX on both sides (downscale only) and at most MAX_PIXELS in total.
  - GEOLOC_THERMAL_CLAHE off (refused so that a future change cannot silently diverge).

torch is imported inside functions (see low_alt/__init__.py).
"""
import os

import numpy as np

from . import sat_tiles, uav_query

SAMF_PX = uav_query.SAMF_PX
# Larger windows stay on the CPU. Peak GPU memory is ~13 bytes/px (float32 window, mask, valid values + sorted copy);
# the largest level (1810 m) at 0.28 m/px is ~42 M px, ~0.5 GB.
MAX_PIXELS = int(os.environ.get("GEOLOC_GPU_PREP_MAX_PX", 250_000_000))

_W = {}                            # (device, n_in, n_out) -> overlap-weight matrix (n_out x n_in), float32.


def supported(tad, device):
    """Return (ok, reason): GPU preparation needs CUDA, no TAD model and the plain stretch."""
    import torch
    if tad is not None:
        return False, "a TAD model is loaded (GEOLOC_TAD is not 'off')"
    if os.environ.get("GEOLOC_THERMAL_CLAHE") == "1":
        return False, "GEOLOC_THERMAL_CLAHE=1"
    if not torch.cuda.is_available() or not str(device).startswith("cuda"):
        return False, "CUDA is not available"
    return True, ""


def area_weights(n_in, device, n_out=SAMF_PX):
    """Return cv2.INTER_AREA as an (n_out, n_in) matrix: W[i, j] = overlap of source pixel j with [i s, (i + 1) s) / s,
    s = n_in / n_out."""
    import torch
    key = (str(device), n_in, n_out)
    if key not in _W:
        s = n_in / n_out
        j = torch.arange(n_in, dtype=torch.float64, device=device)[None, :]
        lo = torch.arange(n_out, dtype=torch.float64, device=device)[:, None] * s
        hi = lo + s
        ov = (torch.minimum(j + 1.0, hi) - torch.maximum(j, lo)).clamp_min(0.0)
        _W[key] = (ov / s).to(torch.float32)
        if len(_W) > 64:                                     # Bounded cache; a run has few distinct tile sizes.
            _W.pop(next(iter(_W)))
    return _W[key]


def _percentiles(sorted_vals, qs):
    """Return np.percentile(method='linear') of an ascending 1-D tensor for each q in qs (0-100); float64 index arithmetic."""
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
    """Return the window as a float32 CUDA tensor.

    uint16 is transferred as-is and widened on the GPU (int16 view -> int32 -> & 0xFFFF), which is exact without
    torch uint16 arithmetic."""
    import torch
    win = np.ascontiguousarray(win)
    if win.dtype == np.uint16:
        t = torch.from_numpy(win.view(np.int16)).to(device, non_blocking=True)
        t = t.to(torch.int32)
        t &= 0xFFFF
        return t.to(torch.float32)
    return torch.from_numpy(win.astype(np.float32)).to(device, non_blocking=True)


def tile_to_samf_px_gpu(win, nodata, device="cuda"):
    """Convert a map window to (256 x 256 float32 in [0, 1], valid_frac), or (None, valid_frac) when mostly no-data.

    Mirrors sat_tiles.tile_to_samf_px -> uav_query.to_samf_px with tad=None:
        valid = win != nodata  (or win > 0 without a nodata value)
        y = clip((x - p1) / max(p99 - p1, 1e-6), 0, 1) over valid pixels; no-data := mean(y[valid])
        out = INTER_AREA(y, 256 x 256);  m = INTER_AREA(valid, 256 x 256) >= 0.5;  out[~m] = 0
    Works in place on the large tensor to stay near 13 bytes/px.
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
    t.sub_(lo).div_(max(hi - lo, 1e-6)).clamp_(0.0, 1.0)                       # y, computed in place.
    mean = float(torch.where(valid, t, torch.zeros_like(t)).sum(dtype=torch.float64)) / n_valid
    t.masked_fill_(~valid, mean)
    Wy, Wx = area_weights(h, device), area_weights(w, device)
    out = Wy @ t @ Wx.T
    del t
    m = (Wy @ valid.to(torch.float32) @ Wx.T) >= 0.5
    out = torch.where(m, out, torch.zeros_like(out))
    return out.cpu().numpy().astype(np.float32), frac


def usable(win_shape):
    """Return True for a pure downscale within the size cap."""
    h, w = win_shape
    return h >= SAMF_PX and w >= SAMF_PX and h * w <= MAX_PIXELS
