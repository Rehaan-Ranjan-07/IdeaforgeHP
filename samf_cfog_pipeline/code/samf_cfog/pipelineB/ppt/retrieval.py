"""Find the rough area: compare a flattened drone photo with pre-cut map squares ("tiles").

Each tile and the photo get a short "summary" (a vector) from DINOv2, a free (Apache-2.0)
self-supervised image model; the most similar tiles are the candidate areas. Descriptors for the
whole map are computed once, before testing (the competition's preparation window).
Do NOT swap in DINOv3: its licence bans military use.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .match import prep_u8

_MODELS = {}


class Describer:
    """Global descriptor: L2-normalised [CLS token, mean of patch tokens] of DINOv2."""

    def __init__(self, name: str = "facebook/dinov2-small", size: int = 224, clahe: bool = True):
        import torch
        from transformers import AutoModel
        if name not in _MODELS:
            _MODELS[name] = AutoModel.from_pretrained(name).eval()
        self.model, self.size, self.clahe, self.torch = _MODELS[name], size, clahe, torch
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)

    def __call__(self, images, masks=None, invert=False, batch: int = 32) -> np.ndarray:
        out = []
        masks = masks if masks is not None else [None] * len(images)
        for i in range(0, len(images), batch):
            arr = []
            for img, m in zip(images[i:i + batch], masks[i:i + batch]):
                a = prep_u8(img, m, self.clahe, invert)
                a = cv2.resize(a, (self.size, self.size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
                arr.append((np.repeat(a[..., None], 3, -1) - self.mean) / self.std)
            x = self.torch.from_numpy(np.stack(arr).transpose(0, 3, 1, 2).copy())
            with self.torch.inference_mode():
                h = self.model(pixel_values=x).last_hidden_state
            cls, pat = h[:, 0], h[:, 1:].mean(1)
            d = self.torch.cat([self.torch.nn.functional.normalize(cls, dim=1),
                                self.torch.nn.functional.normalize(pat, dim=1)], 1)
            out.append(self.torch.nn.functional.normalize(d, dim=1).numpy())
        return np.concatenate(out) if out else np.zeros((0, 768), np.float32)


def build_tile_index(ortho, tile_m: float, stride_m: float, describer: Describer, tile_px: int = 224,
                     cache: str | Path | None = None, max_nodata: float = 0.3, progress: bool = True) -> dict:
    """Cut the map into overlapping squares (tile_m wide, every stride_m) and describe each one.
    Tile centres are in the map's CRS (assumed projected, metres)."""
    if cache and Path(cache).exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    b = ortho.ds.bounds
    xs = np.arange(b.left + tile_m / 2, b.right - tile_m / 2 + 1e-6, stride_m)
    ys = np.arange(b.top - tile_m / 2, b.bottom + tile_m / 2 - 1e-6, -stride_m)
    centres, imgs = [], []
    descs = []

    def flush():
        if imgs:
            descs.append(describer(imgs))
            imgs.clear()

    total = len(xs) * len(ys)
    k = 0
    for y in ys:
        for x in xs:
            k += 1
            w = from_bounds(x - tile_m / 2, y - tile_m / 2, x + tile_m / 2, y + tile_m / 2, ortho.ds.transform)
            a = ortho.ds.read(1, window=w, out_shape=(tile_px, tile_px), resampling=Resampling.average,
                              boundless=True, fill_value=0)
            if (a == 0).mean() > max_nodata:
                continue
            centres.append((x, y))
            imgs.append(a)
            if len(imgs) >= 64:
                flush()
            if progress and k % 500 == 0:
                print(f"\r  tiles {k}/{total}", end="", flush=True)
    flush()
    if progress:
        print(f"\r  tiles {total}/{total}, kept {len(centres)}")
    idx = dict(centres=np.array(centres, float), desc=np.concatenate(descs), tile_m=np.float64(tile_m),
               stride_m=np.float64(stride_m))
    if cache:
        np.savez(cache, **idx)
    return idx


def search(idx: dict, query_desc: np.ndarray, prior_xy=None, radius_m: float | None = None, top_k: int = 20):
    """Rank tiles by similarity (max over the given query descriptors, e.g. normal + flipped).
    Optionally keep only tiles within radius_m of the prior position. Returns (order, scores)."""
    sims = (idx["desc"] @ np.atleast_2d(query_desc).T).max(1)
    if prior_xy is not None and radius_m is not None:
        far = np.hypot(*(idx["centres"] - np.asarray(prior_xy)).T) > radius_m + idx["tile_m"] / 2
        sims = np.where(far, -np.inf, sims)
    order = np.argsort(-sims)[:top_k]
    return order, sims[order]
