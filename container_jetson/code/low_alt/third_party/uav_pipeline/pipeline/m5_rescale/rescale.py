"""M5: resize a tile to the satellite map's metres per pixel (default 0.28 m/px).

factor = tile m/px / satellite m/px. All our tiles (0.5-1.8 m/px) are coarser than
0.28 m/px, so they are enlarged x1.8-6.5:
  1. stretch brightness to the 1st-99th percentile of the valid pixels only, and fill
     the no-data area with the mean (no ringing at the border),
  2. the vendored TAD x2 decoder until the image is at least the target size (1-3 passes),
  3. INTER_AREA down to the exact size, undo the stretch, set no-data back to 0.
Shrinking (factor <= 1) uses INTER_AREA only; --upsampler bicubic skips TAD.

The image is scaled about its centre, so the centre stays on the same ground point.
TAD runs on the GPU when the installed torch has CUDA (RTX 4050: ~0.3 s/frame vs
~8.6 s/frame on CPU); a pass that runs out of GPU memory falls back to the CPU.
"""
import sys

import cv2
import numpy as np


def pick_device(want="auto"):
    import torch
    if want == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if want == "cuda" and not torch.cuda.is_available():
        sys.exit("--device cuda asked for, but this torch build has no CUDA "
                 f"(torch {torch.__version__}). Install a CUDA build or use --device cpu.")
    return want


def load_tad(ckpt, tad_dir, device="cpu"):
    """The vendored TAD model (components/tad_upsampler/model.py) with the given checkpoint."""
    import torch
    sys.path.insert(0, str(tad_dir))
    from model import TAD
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    a = ck.get("args", {})
    m = TAD(scale=a.get("scale", 2), in_channels=1, n_feats=a.get("n_feats", 64),
            guide_skip=bool(a.get("guide_skip", 0)))
    m.load_state_dict(ck["model"])
    m.eval().to(device)
    torch.set_grad_enabled(False)
    return m, ck.get("epoch", "?")


def tad_pass(tad, y):
    """One x2 decoder pass on the model's device; CPU fallback if the GPU runs out of memory."""
    import torch
    dev = next(tad.parameters()).device
    t = torch.from_numpy(np.ascontiguousarray(y, np.float32))[None, None]
    try:
        return tad.upscale(t.to(dev))[0, 0].clamp(0, 1).float().cpu().numpy()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        tad.cpu()
        try:
            return tad.upscale(t)[0, 0].clamp(0, 1).numpy()
        finally:
            tad.to(dev)


def rescale(tile, valid, factor, upsampler="tad", tad=None):
    """Resize a square tile by `factor` about its centre. Returns (image, mask, tad_passes)."""
    n = tile.shape[0]
    out_n = max(1, int(round(n * factor)))
    mask = cv2.resize(valid.astype(np.uint8), (out_n, out_n), interpolation=cv2.INTER_NEAREST).astype(bool)
    x = tile.astype(np.float32)
    if out_n <= n:
        out, passes = cv2.resize(x, (out_n, out_n), interpolation=cv2.INTER_AREA), 0
    elif upsampler == "bicubic" or tad is None:
        out, passes = cv2.resize(x, (out_n, out_n), interpolation=cv2.INTER_CUBIC), 0
    else:
        lo, hi = np.percentile(x[valid], (1, 99))
        y = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
        y[~valid] = float(y[valid].mean())
        passes = 0
        while y.shape[0] < out_n:
            y = tad_pass(tad, y)
            passes += 1
        out = cv2.resize(y, (out_n, out_n), interpolation=cv2.INTER_AREA) * (hi - lo) + lo
    out[~mask] = 0
    return out, mask, passes
