"""Learned dense features for the sliding search: DINOv2 patch tokens (Apache-2.0, facebook/dinov2-*).

After flattening, direction and scale are known, so instead of pooling a frame into one global descriptor
(retrieval), we keep DINOv2's per-patch features (one per 14x14 px) and slide the frame's feature grid over the
map's feature grid with the same masked normalised correlation as CFOG (ppt/dense.match_translation, via
Qdesc/Rdesc). Big map windows are processed in overlapping tiles and stitched.
"""
from __future__ import annotations

import numpy as np

_MODELS = {}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _model(name):
    if name not in _MODELS:
        import torch
        from transformers import AutoModel
        from .match import device
        m = AutoModel.from_pretrained(name, use_safetensors=True).eval().to(device())
        if device() == "cuda":
            m = m.half()
        _MODELS[name] = (m, torch, device())
    return _MODELS[name]


def _prep(img, mask, invert=False):
    a = img.astype(np.float32)
    v = a[mask] if mask is not None and mask.any() else a.ravel()
    if v.size > 2_000_000:
        v = v[:: v.size // 2_000_000]
    lo, hi = np.percentile(v, [1, 99]) if v.size else (0.0, 1.0)
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    if invert:
        a = 1 - a
    if mask is not None:
        a = np.where(mask, a, float(np.median(a[mask])) if mask.any() else 0.5)
    return (np.repeat(a[..., None], 3, -1) - MEAN) / STD


def dino_dense(img, mask=None, name="facebook/dinov2-small", layer=-1, tile_tok=40, overlap_tok=6, invert=False):
    """Per-patch DINOv2 features for a (possibly large) gray image -> (H//14, W//14, C), L2-normalised, and the
    token-level mask. layer: hidden-state index (-1 = last)."""
    m, torch, dev = _model(name)
    p = 14
    x = _prep(img, mask, invert)
    H, W = (x.shape[0] // p) * p, (x.shape[1] // p) * p
    x = x[:H, :W]
    th, tw = H // p, W // p
    out = None
    step = tile_tok - 2 * overlap_tok
    ys = list(range(0, max(1, th - tile_tok) + 1, step)) or [0]
    xs = list(range(0, max(1, tw - tile_tok) + 1, step)) or [0]
    if ys[-1] + tile_tok < th:
        ys.append(th - tile_tok)
    if xs[-1] + tile_tok < tw:
        xs.append(tw - tile_tok)
    with torch.no_grad():
        for y0 in ys:
            for x0 in xs:
                hh, ww = min(tile_tok, th - y0), min(tile_tok, tw - x0)
                crop = x[y0 * p:(y0 + hh) * p, x0 * p:(x0 + ww) * p]
                t = torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1)))[None].to(dev)
                if dev == "cuda":
                    t = t.half()
                o = m(pixel_values=t, output_hidden_states=layer != -1)
                hs = o.last_hidden_state if layer == -1 else o.hidden_states[layer]
                f = hs[0, 1 + getattr(m.config, "num_register_tokens", 0):].float()   # drop CLS (+ registers)
                f = f.reshape(hh, ww, -1)
                f = torch.nn.functional.normalize(f, dim=-1).cpu().numpy()
                if out is None:
                    out = np.zeros((th, tw, f.shape[-1]), np.float32)
                # keep the tile's centre part (except at the image border)
                cy0 = 0 if y0 == 0 else overlap_tok
                cx0 = 0 if x0 == 0 else overlap_tok
                cy1 = hh if y0 + hh >= th else hh - overlap_tok
                cx1 = ww if x0 + ww >= tw else ww - overlap_tok
                out[y0 + cy0:y0 + cy1, x0 + cx0:x0 + cx1] = f[cy0:cy1, cx0:cx1]
    tm = None
    if mask is not None:
        mm = mask[:H, :W].reshape(th, p, tw, p).mean(axis=(1, 3))
        tm = mm > 0.9
        out[~tm] = 0
    return out, tm


def pca_fit(feats_list, dim=32):
    """PCA basis (mean, components) from a list of (N, C) feature arrays."""
    X = np.concatenate([f.reshape(-1, f.shape[-1]) for f in feats_list])
    X = X[np.linalg.norm(X, axis=1) > 0]
    if len(X) > 200_000:
        X = X[np.random.default_rng(0).choice(len(X), 200_000, replace=False)]
    mu = X.mean(0)
    _, _, vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, vt[:dim]


def pca_apply(f, basis, mask=None):
    mu, comp = basis
    g = (f.reshape(-1, f.shape[-1]) - mu) @ comp.T
    g = g.reshape(*f.shape[:-1], comp.shape[0]).astype(np.float32)
    g /= np.linalg.norm(g, axis=-1, keepdims=True) + 1e-6
    if mask is not None:
        g[~mask] = 0
    return g
